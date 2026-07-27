"""Generate clear, readable figures for Project Report v16 (Experiment G)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v16"
G_DEV = ROOT / "reports" / "experiment_g" / "dev"
G_FULL = ROOT / "reports" / "experiment_g" / "full"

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
ACCENT = "#1565C0"


def _box(ax, x, y, w, h, text, fc=LIGHT, ec=TEAL, fs=11, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.8, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=weight, color="#1a1a1a")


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
    ax.set_title("Milestone timeline since Project Report v15", fontweight="bold", fontsize=16, pad=14)
    steps = [
        (0.3, 6.0, "Experiment G\n design doc\n(SCR, M=5k)", PURPLE),
        (2.5, 6.0, "Incremental\nXGBoost\ninvestigation", BLUE),
        (4.7, 6.0, "G-dev impl.\n+ 10 tests\n25k prefix", BLUE),
        (6.9, 6.0, "G-dev run\n49 evals\nSUPPORT H_G", GREEN),
        (9.1, 6.0, "Full G\n50,241 rows\n65 min", GREEN),
        (11.3, 6.0, "Notebook 13\n dev + full\n executed", LIGHT),
        (1.0, 3.2, "Δ_pair +0.017\nCI excludes 0", ORANGE),
        (3.8, 3.2, "Full G\nΔ_pair +0.021\nREPLICATED", GREEN),
        (6.6, 3.2, "C2 mechanism\n874 support\nΔ +0.041", PURPLE),
        (9.4, 3.2, "Verdict:\nSTRONGLY\nSUPPORTED", GREEN),
    ]
    for x, y, t, fc in steps:
        _box(ax, x, y, 2.0, 1.7, t, fc=fc, fs=10, weight="bold")
    for i in range(5):
        _arrow(ax, 2.3 + i * 2.2, 6.85, 2.5 + i * 2.2, 6.85)
    fig.savefig(OUT / "v16_milestone_timeline.png")
    plt.close(fig)


def fig_protocol():
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Experiment G training corpus vs Experiment F (single-knob change)", fontweight="bold", fontsize=15)
    _box(ax, 0.5, 3.8, 5.5, 1.4, "Experiment F:\n  T_t^F = O ∪ R_t\n  |R_t| = min(10,000, |A_elig|)", fc=BLUE, fs=12, weight="bold")
    _box(ax, 7.0, 3.8, 5.5, 1.4, "Experiment G:\n  T_t^G = O ∪ R_t ∪ M_t\n  |M_t| ≤ 5,000 from A_old", fc=GREEN, fs=12, weight="bold")
    _box(ax, 1.0, 1.2, 3.5, 1.5, "O\n850,868 rows\nfrozen train.csv", fc=LIGHT, fs=11)
    _box(ax, 4.8, 1.2, 3.2, 1.5, "R_t\nrecent 10k\neligible tail", fc=ORANGE, fs=11)
    _box(ax, 8.5, 1.2, 3.2, 1.5, "M_t\nSCR replay\nseed=42", fc=PURPLE, fs=11)
    _arrow(ax, 2.75, 3.8, 2.75, 2.7)
    _arrow(ax, 9.75, 3.8, 9.75, 2.7)
    ax.text(6.5, 0.4, "Both candidates: scratch XGBoost · same FE v2 · same DDAP · Tier-1 coupled counterfactual",
            ha="center", fontsize=11, style="italic")
    fig.savefig(OUT / "v16_g_protocol_diagram.png")
    plt.close(fig)


def fig_dev_vs_full():
    dev = json.loads((G_DEV / "analysis_summary.json").read_text(encoding="utf-8"))
    full = json.loads((G_FULL / "analysis_summary.json").read_text(encoding="utf-8"))
    dp = dev["primary_endpoint"]
    fp = full["primary_endpoint"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    labels = ["G-dev\n(30 sat.)", "Full G\n(78 sat.)"]
    means = [dp["mean"], fp["mean"]]
    ci_lo = [dp["bootstrap_ci_low"], fp["bootstrap_ci_low"]]
    ci_hi = [dp["bootstrap_ci_high"], fp["bootstrap_ci_high"]]
    yerr = [[m - lo for m, lo in zip(means, ci_lo)], [hi - m for m, hi in zip(means, ci_hi)]]
    ax = axes[0]
    bars = ax.bar(labels, means, color=[ACCENT, OK], edgecolor="white", linewidth=1.5, yerr=yerr, capsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Mean paired ΔRecent F1 (G − F)")
    ax.set_title("Primary endpoint: G-dev vs Full G", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontweight="bold")
    ax = axes[1]
    metrics = ["F recent F1", "G recent F1", "Low-F1 blocks F", "Low-F1 blocks G"]
    dev_vals = [0.299, 0.316, 17, 15]
    full_vals = [0.329, 0.349, 26, 22]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w / 2, dev_vals, w, label="G-dev (sat.)", color=ACCENT)
    ax.bar(x + w / 2, full_vals, w, label="Full G (sat.)", color=OK)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, ha="right")
    ax.set_title("Secondary metrics comparison", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(OUT / "v16_g_dev_vs_full_primary.png")
    plt.close(fig)


def fig_paired_delta_full():
    m = pd.read_csv(G_FULL / "matched_f_vs_g.csv")
    sat = m[m["eligible_adaptive_count"].fillna(0) >= 10000]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    ax.plot(sat["train_end_global_index"], sat["f_candidate_recent_f1"], label="F candidate", alpha=0.9)
    ax.plot(sat["train_end_global_index"], sat["g_candidate_recent_f1"], label="G candidate", alpha=0.9)
    ax.set_xlabel("Train-end global index")
    ax.set_ylabel("Recent holdout F1")
    ax.set_title("Full G: F vs G recent F1 (saturated window)", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.hist(sat["paired_delta_recent_f1"], bins=18, color=ACCENT, edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", lw=1.2)
    ax.axvline(sat["paired_delta_recent_f1"].mean(), color=OK, linestyle="-", lw=1.5, label=f"mean={sat['paired_delta_recent_f1'].mean():.3f}")
    ax.set_xlabel("Paired ΔRecent F1 (G − F)")
    ax.set_title("Distribution of paired gains (78 evals)", fontweight="bold")
    ax.legend()
    fig.savefig(OUT / "v16_paired_delta_full.png")
    plt.close(fig)


def fig_c1_c4():
    full = json.loads((G_FULL / "analysis_summary.json").read_text(encoding="utf-8"))
    cats = full["category_aggregate"]
    names = [c["memory_category"].replace("_", "\n") for c in cats]
    f1f = [c["weighted_f_candidate_f1"] for c in cats]
    f1g = [c["weighted_g_candidate_f1"] for c in cats]
    support = [c["total_row_count"] for c in cats]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, f1f, w, label="F candidate", color="#78909C")
    ax.bar(x + w / 2, f1g, w, label="G candidate", color=OK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Weighted F1")
    ax.set_title("C1–C4 mechanism: F vs G by memory category", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.bar(names, support, color=TEAL, edgecolor="white")
    ax.set_ylabel("Holdout row count")
    ax.set_title("Category support counts (full stream)", fontweight="bold")
    ax.tick_params(axis="x", labelsize=9)
    fig.savefig(OUT / "v16_c1_c4_mechanism.png")
    plt.close(fig)


def fig_coverage_phases():
    full = json.loads((G_FULL / "analysis_summary.json").read_text(encoding="utf-8"))
    phases = full["coverage_phases"]
    labels = list(phases.keys())
    cov = [phases[k]["mean_old_vector_coverage"] * 100 for k in labels]
    novel = [phases[k]["mean_novel_vector_fraction"] * 100 for k in labels]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, cov, w, label="Old FE-vector coverage %", color=ACCENT)
    ax.bar(x + w / 2, novel, w, label="Novel vs R_t %", color=OK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l.capitalize()}\nstream phase" for l in labels])
    ax.set_ylabel("Percentage")
    ax.set_title("Replay memory coverage degrades as |A_old| grows (fixed M=5,000)", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(cov):
        ax.text(i - w / 2, v + 1, f"{v:.0f}%", ha="center", fontweight="bold")
    fig.savefig(OUT / "v16_replay_coverage_phases.png")
    plt.close(fig)


def fig_c2_consistency():
    c2 = pd.read_csv(G_FULL / "c2_consistency_analysis.csv")
    outcomes = c2["outcome"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {"G_gt_F": OK, "G_eq_F": "#90A4AE", "G_lt_F": "#C62828"}
    labels = [str(k) for k in outcomes.index]
    vals = outcomes.values
    ax.bar(labels, vals, color=[colors.get(l, TEAL) for l in labels], edgecolor="white")
    ax.set_ylabel("Number of evaluations with C2 rows")
    ax.set_title(f"C2 replay-only consistency (total C2 support = {c2['row_count'].sum()} rows)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.5, str(v), ha="center", fontweight="bold")
    fig.savefig(OUT / "v16_c2_consistency.png")
    plt.close(fig)


def fig_pipeline_arc():
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title("URL adaptive learning research arc (Experiments A–G)", fontweight="bold", fontsize=15)
    exps = [
        ("A", "Full\nadaptive", RED),
        ("B", "MAGG", LIGHT),
        ("C", "PPAW", LIGHT),
        ("D", "RWR\n10k", ORANGE),
        ("E", "DDAP", BLUE),
        ("F", "External\nvalid.", GREEN),
        ("G", "Replay\nmemory", PURPLE),
    ]
    for i, (name, desc, fc) in enumerate(exps):
        _box(ax, 0.3 + i * 1.95, 0.8, 1.7, 1.6, f"Exp {name}\n{desc}", fc=fc, fs=10, weight="bold")
        if i < len(exps) - 1:
            _arrow(ax, 2.0 + i * 1.95, 1.6, 2.3 + i * 1.95, 1.6)
    fig.savefig(OUT / "v16_url_pipeline_arc.png")
    plt.close(fig)


def fig_verdict_table():
    full = json.loads((G_FULL / "analysis_summary.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")
    rows = [
        ["Primary Δ_pair (78 sat.)", f"+{full['primary_endpoint']['mean']:.4f}", f"CI [{full['primary_endpoint']['bootstrap_ci_low']:.4f}, {full['primary_endpoint']['bootstrap_ci_high']:.4f}]"],
        ["Dev → Full replication", full["dev_full_replication"], "Both CIs exclude zero"],
        ["Replay hypothesis", full["replay_hypothesis_verdict"], "C2 Δ +0.041 weighted"],
        ["Architecture verdict", full["architecture_verdict"], "Hist F1: G slightly below F"],
        ["Leakage", "0 violations (97 evals)", "PASS"],
        ["Block outcomes", "69 G wins / 1 tie / 8 losses", "Saturated window"],
        ["Low-F1 blocks", "26 → 22", "Threshold 0.20"],
        ["Runtime overhead", "~0%", "+5k rows, same train time"],
    ]
    table = ax.table(cellText=rows, colLabels=["Metric", "Result", "Notes"], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    ax.set_title("Experiment G confirmatory verdict summary", fontweight="bold", fontsize=15, pad=20)
    fig.savefig(OUT / "v16_g_verdict_summary.png")
    plt.close(fig)


def main():
    fig_timeline()
    fig_protocol()
    fig_dev_vs_full()
    fig_paired_delta_full()
    fig_c1_c4()
    fig_coverage_phases()
    fig_c2_consistency()
    fig_pipeline_arc()
    fig_verdict_table()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
