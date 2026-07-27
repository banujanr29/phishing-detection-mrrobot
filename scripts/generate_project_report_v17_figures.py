"""Generate clear, readable figures for Project Report v17 (Notebook 14 evaluation)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v17"
EVAL = ROOT / "reports" / "final_model_evaluation"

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
V1_COLOR = "#78909C"
F_COLOR = ACCENT
G_COLOR = OK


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
    ax.set_title("Milestone timeline since Project Report v16", fontweight="bold", fontsize=16, pad=14)
    steps = [
        (0.3, 6.0, "Design audit\n3-world protocol\n+ leakage check", PURPLE),
        (2.5, 6.0, "Phase 1\nFreeze Historical\nRecent Mixed", BLUE),
        (4.7, 6.0, "Phase 2\nG recovery\nG_RECOVERY\nVERIFIED", GREEN),
        (6.9, 6.0, "Phase 3\nScore v1.0 F G\nBootstrap B=2000", ORANGE),
        (9.1, 6.0, "Notebook 14\nexecuted\nartefact-only", LIGHT),
        (11.3, 6.0, "Project Report\nv17 + figures\n+ PDF", LIGHT),
        (1.0, 3.2, "Mixed ΔF1\n+0.158\nCI excludes 0", GREEN),
        (3.8, 3.2, "Recent F1\nF: 0.570\nG: 0.593", ACCENT),
        (6.6, 3.2, "Historical cost\nF −0.012\nvs v1.0", ORANGE),
        (9.4, 3.2, "URL arc\nclosed\nA–G + eval", GREEN),
    ]
    for x, y, t, fc in steps:
        _box(ax, x, y, 2.0, 1.7, t, fc=fc, fs=10, weight="bold")
    for i in range(5):
        _arrow(ax, 2.3 + i * 2.2, 6.85, 2.5 + i * 2.2, 6.85)
    fig.savefig(OUT / "v17_milestone_timeline.png")
    plt.close(fig)


def fig_three_worlds():
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("Three evaluation worlds (post-experiment snapshot)", fontweight="bold", fontsize=15)
    _box(ax, 0.4, 3.5, 3.6, 2.0,
         "Historical_Final\ntest.csv\n106,359 rows\n6.1% phishing", fc=BLUE, fs=11, weight="bold")
    _box(ax, 4.7, 3.5, 3.6, 2.0,
         "Recent_Final\nDeepURLBench Jan 2023\n49,883 rows\n21.5% phishing", fc=ORANGE, fs=11, weight="bold")
    _box(ax, 9.0, 3.5, 3.6, 2.0,
         "Mixed_Final\n50:50 row-balanced\n99,766 rows\nCombined CM F1", fc=GREEN, fs=11, weight="bold")
    _box(ax, 1.5, 0.8, 10.0, 1.8,
         "Models scored at threshold 0.5:\n"
         "v1.0 (original champion) · F v1.59 (deployed) · G counterfactual (recovered, never deployed)",
         fc=LIGHT, fs=11)
    for x in [2.2, 6.5, 10.8]:
        _arrow(ax, x, 3.5, x, 2.6)
    fig.savefig(OUT / "v17_three_worlds_diagram.png")
    plt.close(fig)


def fig_f1_three_worlds():
    summary = json.loads((EVAL / "experiment_summary.json").read_text(encoding="utf-8"))
    f1 = summary["f1_matrix"]
    worlds = ["Historical", "Recent", "Mixed"]
    models = ["v1.0", "F v1.59", "G counterfactual"]
    keys = ["v1.0", "F_v1.59", "G_counterfactual"]
    colors = [V1_COLOR, F_COLOR, G_COLOR]
    data = [[f1[w.lower()][k] for k in keys] for w in worlds]
    x = np.arange(len(worlds))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (model, color) in enumerate(zip(models, colors)):
        vals = [row[i] for row in data]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=model, color=color, edgecolor="white", linewidth=1.2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(worlds, fontsize=12)
    ax.set_ylabel("F1 score (threshold = 0.5)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Endpoint F1 across three frozen evaluation worlds", fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(OUT / "v17_f1_three_worlds.png")
    plt.close(fig)


def fig_dataset_construction():
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.set_title("Phase 1: Dataset freeze pipeline (no model scoring)", fontweight="bold", fontsize=15)
    _box(ax, 0.3, 2.8, 2.4, 1.5, "test.csv\n106,359", fc=BLUE, fs=11)
    _box(ax, 3.2, 2.8, 2.8, 1.5, "DeepURLBench\nJan 2023 slice\n50k → 49,883", fc=ORANGE, fs=11)
    _box(ax, 6.7, 2.8, 2.4, 1.5, "Overlap\naudit\n117 removed", fc=RED, fs=11)
    _box(ax, 9.6, 2.8, 2.8, 1.5, "Mixed_Final\n49,883 + 49,883\nseed=42", fc=GREEN, fs=11)
    _arrow(ax, 2.7, 3.55, 3.2, 3.55)
    _arrow(ax, 6.0, 3.55, 6.7, 3.55)
    _arrow(ax, 9.1, 3.55, 9.6, 3.55)
    _box(ax, 1.0, 0.6, 11.0, 1.5,
         "Outputs: historical_final_test.parquet · recent_final_test.parquet · mixed_final_test.parquet\n"
         "         final_test_metadata.json · test_freeze_manifest.json (SHA-256 before scoring)",
         fc=LIGHT, fs=10)
    _arrow(ax, 6.5, 2.8, 6.5, 2.1)
    fig.savefig(OUT / "v17_dataset_construction.png")
    plt.close(fig)


def fig_g_recovery():
    manifest = json.loads((EVAL / "models" / "recovery_manifest.json").read_text(encoding="utf-8"))
    metrics = ["Recent F1", "Recent Prec.", "Recent Rec.", "Historical F1"]
    expected = [
        manifest["expected_recent"]["recent_f1"],
        manifest["expected_recent"]["recent_precision"],
        manifest["expected_recent"]["recent_recall"],
        manifest["expected_historical_f1"],
    ]
    recovered = [
        manifest["recovered_recent"]["f1"],
        manifest["recovered_recent"]["precision"],
        manifest["recovered_recent"]["recall"],
        manifest["recovered_historical_f1"],
    ]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w / 2, expected, w, label="Expected (Exp G log)", color=V1_COLOR, edgecolor="white")
    ax.bar(x + w / 2, recovered, w, label="Recovered G model", color=G_COLOR, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel("Metric value")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"G recovery verification — status: {manifest['status']}", fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    for i, (e, r) in enumerate(zip(expected, recovered)):
        ax.text(i - w / 2, e + 0.02, f"{e:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.text(i + w / 2, r + 0.02, f"{r:.3f}", ha="center", fontsize=9, fontweight="bold")
    fig.savefig(OUT / "v17_g_recovery_verification.png")
    plt.close(fig)


def fig_bootstrap_mixed():
    bootstrap = json.loads((EVAL / "bootstrap_results.json").read_text(encoding="utf-8"))
    comparisons = [
        ("F − v1.0\nRecent", "recent|F_v1.59_vs_v1.0"),
        ("F − v1.0\nMixed", "mixed|F_v1.59_vs_v1.0"),
        ("F − v1.0\nHistorical", "historical|F_v1.59_vs_v1.0"),
        ("G − F\nRecent", "recent|G_counterfactual_vs_F_v1.59"),
        ("G − F\nMixed", "mixed|G_counterfactual_vs_F_v1.59"),
    ]
    labels = [c[0] for c in comparisons]
    means = [bootstrap[c[1]]["mean_delta_f1"] for c in comparisons]
    ci_lo = [bootstrap[c[1]]["ci_low"] for c in comparisons]
    ci_hi = [bootstrap[c[1]]["ci_high"] for c in comparisons]
    yerr = [[m - lo for m, lo in zip(means, ci_lo)], [hi - m for m, hi in zip(means, ci_hi)]]
    colors = [OK if m > 0 else "#C62828" for m in means]
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(labels, means, color=colors, edgecolor="white", linewidth=1.5, yerr=yerr, capsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Mean ΔF1 (95% bootstrap CI, B=2000)")
    ax.set_title("Paired bootstrap comparisons across evaluation worlds", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for b, m, lo, hi in zip(bars, means, ci_lo, ci_hi):
        y = m + 0.008 if m >= 0 else m - 0.015
        ax.text(b.get_x() + b.get_width() / 2, y,
                f"{m:+.3f}\n[{lo:+.3f}, {hi:+.3f}]",
                ha="center", va="bottom" if m >= 0 else "top", fontsize=9, fontweight="bold")
    fig.savefig(OUT / "v17_bootstrap_mixed.png")
    plt.close(fig)


def fig_stability_plasticity():
    summary = json.loads((EVAL / "experiment_summary.json").read_text(encoding="utf-8"))
    f1 = summary["f1_matrix"]
    models = ["v1.0", "F v1.59", "G counterfactual"]
    keys = ["v1.0", "F_v1.59", "G_counterfactual"]
    colors = [V1_COLOR, F_COLOR, G_COLOR]
    fig, ax = plt.subplots(figsize=(9, 7))
    for model, key, color in zip(models, keys, colors):
        hist = f1["historical"][key]
        recent = f1["recent"][key]
        ax.scatter(hist, recent, s=200, color=color, edgecolor="white", linewidth=2, zorder=3, label=model)
        ax.annotate(model, (hist, recent), xytext=(8, 8), textcoords="offset points", fontsize=10, fontweight="bold")
    ax.set_xlabel("Historical_Final F1 (stability axis)")
    ax.set_ylabel("Recent_Final F1 (plasticity axis)")
    ax.set_title("Stability–plasticity tradeoff at endpoint models", fontweight="bold")
    ax.set_xlim(0.88, 0.94)
    ax.set_ylim(0.35, 0.65)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=10)
    ax.plot([0.88, 0.94], [0.35, 0.65], "k--", alpha=0.2, label="Diagonal (no tradeoff)")
    fig.savefig(OUT / "v17_stability_plasticity.png")
    plt.close(fig)


def fig_error_mechanism():
    metrics = pd.read_csv(EVAL / "model_metrics.csv")
    v1 = metrics[metrics["model"] == "v1.0"].set_index("world")
    f59 = metrics[metrics["model"] == "F_v1.59"].set_index("world")
    worlds = ["historical", "recent", "mixed"]
    labels = ["Historical", "Recent", "Mixed"]
    delta_fp = [f59.loc[w, "fp"] - v1.loc[w, "fp"] for w in worlds]
    delta_fn = [f59.loc[w, "fn"] - v1.loc[w, "fn"] for w in worlds]
    x = np.arange(len(worlds))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - w / 2, delta_fp, w, label="ΔFP (F − v1.0)", color=ACCENT, edgecolor="white")
    ax.bar(x + w / 2, delta_fn, w, label="ΔFN (F − v1.0)", color=ORANGE, edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Count change (negative = improvement)")
    ax.set_title("Error decomposition: F v1.59 vs v1.0 (threshold = 0.5)", fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    for i, (fp, fn) in enumerate(zip(delta_fp, delta_fn)):
        ax.text(i - w / 2, fp + (200 if fp >= 0 else -400), f"{fp:+,}", ha="center", fontsize=9, fontweight="bold")
        ax.text(i + w / 2, fn + (200 if fn >= 0 else -400), f"{fn:+,}", ha="center", fontsize=9, fontweight="bold")
    fig.savefig(OUT / "v17_error_mechanism.png")
    plt.close(fig)


def fig_url_arc_closure():
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title("URL research arc closure: Experiments A–G + post-experiment evaluation", fontweight="bold", fontsize=15)
    exps = [
        ("A", "Full\nadaptive", RED),
        ("B", "MAGG", LIGHT),
        ("C", "PPAW", LIGHT),
        ("D", "RWR\n10k", ORANGE),
        ("E", "DDAP", BLUE),
        ("F", "External\nvalid.", GREEN),
        ("G", "Replay\nmemory", PURPLE),
        ("14", "Three-world\nendpoint eval", ACCENT),
    ]
    for i, (name, desc, fc) in enumerate(exps):
        _box(ax, 0.2 + i * 1.85, 0.8, 1.65, 1.6, f"{'NB' if name == '14' else 'Exp'} {name}\n{desc}", fc=fc, fs=10, weight="bold")
        if i < len(exps) - 1:
            _arrow(ax, 1.85 + i * 1.85, 1.6, 2.05 + i * 1.85, 1.6)
    fig.savefig(OUT / "v17_url_arc_closure.png")
    plt.close(fig)


def main():
    fig_timeline()
    fig_three_worlds()
    fig_f1_three_worlds()
    fig_dataset_construction()
    fig_g_recovery()
    fig_bootstrap_mixed()
    fig_stability_plasticity()
    fig_error_mechanism()
    fig_url_arc_closure()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
