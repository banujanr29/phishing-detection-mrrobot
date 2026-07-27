"""Generate clear, readable figures for Project Report v15."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v15"
OUT.mkdir(parents=True, exist_ok=True)

EXP_E = ROOT / "reports" / "experiment_e" / "dev"
EXP_F = ROOT / "reports" / "experiment_f"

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
WARN = "#EF6C00"


def _box(ax, x, y, w, h, text, fc=LIGHT, ec=TEAL, fs=11, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.8, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=weight, color="#1a1a1a", wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
        linewidth=1.6, color=TEAL,
    ))


def fig_timeline():
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    ax.set_title("Milestone timeline since Project Report v14", fontweight="bold", fontsize=16, pad=14)
    steps = [
        (0.4, 6.2, "E-dev\npromotion\npost-mortem", PURPLE),
        (2.6, 6.2, "DeepURLBench\nacquisition\n+ audit", BLUE),
        (4.8, 6.2, "Stream freeze\n158 overlaps\nremoved", GREEN),
        (7.0, 6.2, "Experiment F\npre-register\n+ 7 tests", BLUE),
        (9.2, 6.2, "Full F run\n50,241 rows\n43 min", GREEN),
        (11.4, 6.2, "Notebook 12\nexecuted\nviva-ready", LIGHT),
        (1.5, 3.6, "59 promotions\nv1.0 → v1.59", ORANGE),
        (4.2, 3.6, "0 leakage\nviolations", GREEN),
        (6.9, 3.6, "Sequential δ\naccumulation\n−0.0137 F1", RED),
        (9.6, 3.6, "Verdict:\nMODERATE\nEXTERNAL SUPPORT", PURPLE),
    ]
    for x, y, t, fc in steps:
        _box(ax, x, y, 2.0, 1.6, t, fc=fc, fs=10, weight="bold")
    for i in range(5):
        _arrow(ax, 2.4 + i * 2.2, 7.0, 2.6 + i * 2.2, 7.0)
    fig.savefig(OUT / "v15_milestone_timeline.png")
    plt.close(fig)


def fig_e_postmortem():
    comp = pd.read_csv(EXP_E / "dual_distribution_comparison.csv")
    prom = comp[comp["promoted"] == True]  # noqa: E712
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    ax.bar(["All evals", "Promoted (9)", "Rejected (48)"],
           [comp["delta_recent_f1"].mean(), prom["delta_recent_f1"].mean(),
            comp[~comp["promoted"]]["delta_recent_f1"].mean()],
           color=[TEAL, OK, "#90A4AE"], edgecolor="white", linewidth=1.2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Mean ΔRecent F1")
    ax.set_title("Experiment E-dev: Promotion Magnitude", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate([comp["delta_recent_f1"].mean(), prom["delta_recent_f1"].mean(),
                           comp[~comp["promoted"]]["delta_recent_f1"].mean()]):
        ax.text(i, v + 0.0003, f"{v:.5f}", ha="center", fontsize=11, fontweight="bold")

    ax = axes[1]
    tiers = ["Easy", "Medium", "Hard"]
    counts = [0, 1, 8]
    ax.bar(tiers, counts, color=[BAD if c == 0 else OK for c in counts], edgecolor="white")
    ax.set_ylabel("Promotion count")
    ax.set_title("Promotions by tier (E-dev)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for i, c in enumerate(counts):
        ax.text(i, c + 0.15, str(c), ha="center", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "v15_e_postmortem.png")
    plt.close(fig)


def fig_deepurlbench_audit():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    ax.set_title("DeepURLBench External Dataset Audit Summary", fontweight="bold", fontsize=16, pad=16)
    rows = [
        ("Source", "DeepInstinct/DeepURLBench (Hugging Face)"),
        ("Temporal slice", "2022-12-01 → 2022-12-02"),
        ("Pre-clean rows", "50,399"),
        ("After internal overlap removal", "50,241 (−158 normalized overlaps)"),
        ("Prevalence", "16.78% phishing"),
        ("Raw internal overlap (final)", "0"),
        ("Normalized internal overlap (final)", "0"),
        ("PhiUSIIL overlap (retained)", "54 raw / 321 normalized"),
        ("FE v2 unseen vectors", "71.8%"),
        ("FE label conflicts (retained)", "851"),
        ("Frozen SHA-256", "496adde2…e257e8640"),
    ]
    y = 0.92
    for label, val in rows:
        ax.text(0.05, y, label + ":", fontsize=13, fontweight="bold", transform=ax.transAxes)
        ax.text(0.42, y, val, fontsize=13, transform=ax.transAxes)
        y -= 0.085
    fig.savefig(OUT / "v15_deepurlbench_audit.png")
    plt.close(fig)


def fig_f_protocol():
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("Experiment F — External DDAP Temporal Protocol", fontweight="bold", fontsize=16, pad=14)
    _box(ax, 0.5, 6.0, 2.4, 1.2, "Past verified\nDeepURLBench\nobservations", fc=BLUE)
    _arrow(ax, 2.9, 6.6, 3.5, 6.6)
    _box(ax, 3.5, 6.0, 2.4, 1.2, "Latest W=10,000\neligible rows\n(RWR)", fc=GREEN)
    _arrow(ax, 5.9, 6.6, 6.5, 6.6)
    _box(ax, 6.5, 6.0, 2.4, 1.2, "Train candidate\nO ∪ W rows\n(PPAW OFF)", fc=ORANGE)
    _arrow(ax, 8.9, 6.6, 9.5, 6.6)
    _box(ax, 9.5, 6.0, 2.4, 1.2, "FREEZE\ncandidate", fc=PURPLE, weight="bold")
    _arrow(ax, 6.0, 6.0, 6.0, 5.2)
    _box(ax, 4.5, 4.0, 3.0, 1.0, "Next H=500\nunseen holdout", fc=RED, weight="bold")
    _arrow(ax, 6.0, 4.0, 6.0, 3.2)
    _box(ax, 3.5, 2.0, 5.0, 1.0, "World A: recent F1  |  World B: historical F1", fc=LIGHT, weight="bold")
    _box(ax, 0.5, 0.5, 5.5, 1.2,
         "PROMOTE iff:\noverlap=0 ∧ ΔRecent F1>0 ∧ ΔHist F1≥−δ\n(δ=0.004945 frozen from E)", fc=GREEN, fs=10)
    _box(ax, 7.0, 0.5, 5.0, 1.2,
         "Start: v1.0 champion\nNOT E-dev v1.9\nNo PhiUSIIL history", fc=BLUE, fs=10)
    fig.savefig(OUT / "v15_f_ddap_protocol.png")
    plt.close(fig)


def fig_e_vs_f():
    labels = ["Promotions", "Evaluations", "Promotion rate (%)", "Mean ΔRecent F1 ×1000"]
    e_vals = [9, 57, 9 / 57 * 100, 0.000565 * 1000]
    f_vals = [59, 97, 59 / 97 * 100, 0.005685 * 1000]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x - w / 2, e_vals, w, label="Experiment E (PhiUSIIL)", color=TEAL)
    b2 = ax.bar(x + w / 2, f_vals, w, label="Experiment F (DeepURLBench)", color=WARN)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_title("Experiment E vs F — Descriptive Comparison", fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(f_vals) * 0.02,
                    f"{h:.2f}", ha="center", fontsize=10, fontweight="bold")
    fig.savefig(OUT / "v15_e_vs_f_comparison.png")
    plt.close(fig)


def fig_f_outcomes():
    comp = pd.read_csv(EXP_F / "dual_distribution_comparison.csv")
    comp = comp.sort_values("train_end_global_index")
    prom = comp[comp["promoted"] == True]  # noqa: E712
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    ax = axes[0]
    ax.plot(comp["train_end_global_index"], comp["delta_recent_f1"], "o-", color=TEAL, alpha=0.5, label="All evals")
    ax.scatter(prom["train_end_global_index"], prom["delta_recent_f1"], c=OK, s=70, zorder=5, label="Promoted")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("ΔRecent F1")
    ax.set_title("Experiment F: ΔRecent F1 Across 97 DDAP Evaluations", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    hist = pd.read_csv(EXP_F / "historical_stability.csv")
    ax = axes[1]
    ax.plot(range(len(hist)), hist["historical_f1"], "o-", color=BAD, lw=2)
    ax.axhline(hist.iloc[0]["historical_f1"], color=TEAL, ls="--", label="v1.0 baseline")
    ax.axhline(hist.iloc[0]["historical_f1"] - 0.004945, color=WARN, ls=":", label="v1.0 − δ")
    ax.set_xlabel("Deployed version index (v1.0 → v1.59)")
    ax.set_ylabel("Historical validation F1")
    ax.set_title("Sequential Historical Drift (δ accumulation)", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "v15_f_outcomes.png")
    plt.close(fig)


def fig_persistence():
    path = EXP_F / "persistence_analysis.csv"
    if not path.exists() or path.stat().st_size < 10:
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.axhline(0, color="black", lw=0.8)
    ax.scatter(df["future_holdout_start"], df["delta_f1_promoted_vs_replaced"],
               alpha=0.35, s=25, c=np.where(df["delta_f1_promoted_vs_replaced"] > 0, OK, BAD))
    rate = (df["delta_f1_promoted_vs_replaced"] > 0).mean()
    ax.set_xlabel("Future holdout start index")
    ax.set_ylabel("ΔF1 (promoted − replaced)")
    ax.set_title(f"Experiment F Persistence — positive rate: {rate:.1%} (n={len(df)})", fontweight="bold")
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "v15_f_persistence.png")
    plt.close(fig)


def fig_tests_summary():
    fig, ax = plt.subplots(figsize=(10, 5))
    tests = [
        "Frozen W,H,δ,threshold",
        "Overlap removal",
        "Chronology preserved",
        "v1.0 bootstrap isolated",
        "Leakage audit disjoint",
        "Smoke run artefacts",
        "Per-sample alignment",
    ]
    ax.barh(tests, [1] * len(tests), color=OK, height=0.6)
    ax.set_xlim(0, 1.3)
    ax.set_title("Experiment F Protocol Tests — 7/7 passed", fontweight="bold")
    ax.set_xlabel("Status")
    for i, t in enumerate(tests):
        ax.text(1.05, i, "PASS", va="center", fontsize=12, fontweight="bold", color=OK)
    ax.set_xticks([])
    fig.savefig(OUT / "v15_f_tests.png")
    plt.close(fig)


def main():
    fig_timeline()
    fig_e_postmortem()
    fig_deepurlbench_audit()
    fig_f_protocol()
    fig_e_vs_f()
    fig_f_outcomes()
    fig_persistence()
    fig_tests_summary()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
