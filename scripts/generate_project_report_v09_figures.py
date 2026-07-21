"""Generate clear milestone diagrams for Project Report v09 (Notebook 08)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v09"
METRICS = ROOT / "reports" / "evaluation" / "evaluation_metrics.csv"
SHAP_IMP = ROOT / "reports" / "evaluation" / "shap_feature_importance.csv"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.45,
    }
)

TEAL = "#2F4F4F"
OK = "#2E7D32"
LIGHT = "#E8F1F1"
ACCENT = "#1B6B6B"
GOLD = "#C4A35A"
SOFT = "#F7FBFA"
WARN = "#FFF3CD"
RED = "#C62828"


def _box(ax, x, y, w, h, text, fc=LIGHT, ec=TEAL, fontsize=11, weight="normal"):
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
        fontsize=fontsize,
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


def fig_progress():
    fig, ax = plt.subplots(figsize=(14.0, 6.2))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("Research Progress — Milestone v09 (Notebook 08)", fontweight="bold", color=TEAL, pad=12)
    stages = [
        (0.3, "01–07\nStatic pipeline\nfrozen", LIGHT, TEAL),
        (3.0, "Champion\nLightGBM\nbundle", "#D8F3DC", OK),
        (5.7, "NB08\nTest once\n+ SHAP", "#D8F3DC", OK),
        (8.4, "Limitations\ncoupling +\nceiling", WARN, GOLD),
        (11.1, "Next\nNB09\nAdaptive", WARN, GOLD),
    ]
    for x, text, fc, ec in stages:
        _box(ax, x, 2.3, 2.4, 2.4, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    for i in range(len(stages) - 1):
        _arrow(ax, stages[i][0] + 2.4, 3.5, stages[i + 1][0] - 0.05, 3.5)
    _box(
        ax,
        0.5,
        0.35,
        13.0,
        1.5,
        "Static supervised pipeline closed. Adaptive learning begins only after this freeze.",
        fc=SOFT,
        ec=ACCENT,
        fontsize=12,
    )
    path = OUT / "v09_progress_timeline.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_test_metrics():
    m = pd.read_csv(METRICS).iloc[0]
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    values = [m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"], m["pr_auc"]]
    bars = ax.bar(labels, values, color=OK, edgecolor="white")
    ax.set_ylim(0.995, 1.0005)
    ax.set_ylabel("Score")
    ax.set_title("LightGBM Champion — Frozen Test Metrics (n = 106,359)", fontweight="bold", color=TEAL)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.00015, f"{v:.4f}", ha="center", fontsize=11)
    ax.axhline(1.0, color="#888888", linestyle="--", linewidth=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.02,
        f"FP = {int(m['false_positive'])}   |   FN = {int(m['false_negative'])}   |   perfect scores still require coupling caveats",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    path = OUT / "v09_test_metrics.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_shap_top():
    imp = pd.read_csv(SHAP_IMP).head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    ax.barh(imp["feature"], imp["mean_abs_shap"], color=ACCENT, edgecolor="white")
    ax.set_xlabel("Mean |SHAP| (test sample)")
    ax.set_title("Top SHAP Features — LightGBM Champion", fontweight="bold", color=TEAL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for y, v in enumerate(imp["mean_abs_shap"]):
        ax.text(v + 0.05, y, f"{v:.2f}", va="center", fontsize=11)
    path = OUT / "v09_shap_top_features.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_limitations():
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title("Notebook 08 Limitations → Adaptive Learning Motivation", fontweight="bold", color=RED, pad=12)
    _box(ax, 0.4, 4.6, 6.0, 2.4, "CEILING\nTest F1 = 1.0000\nTuning gains were tiny\nDo not claim SOTA leaps", WARN, GOLD, 12, "bold")
    _box(ax, 7.0, 4.6, 6.0, 2.4, "COUPLING\nTranco ↔ legitimate\nPhishTank ↔ phishing\nNot open-web proof", "#FFEBEE", RED, 12, "bold")
    _box(ax, 2.0, 1.2, 9.5, 2.6, "NEXT: Notebook 09 Adaptive Learning\nIncorporate newly verified URLs • monitor shift • update when appropriate\nStatic baseline remains the comparison anchor", "#D8F3DC", OK, 12, "bold")
    path = OUT / "v09_limitations_transition.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_flow():
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("Notebook 08 Orchestration Flow", fontweight="bold", color=TEAL, pad=12)
    steps = [
        (0.3, "Load test\n+ metadata", LIGHT),
        (2.6, "Load\nModelBundle", LIGHT),
        (4.9, "Evaluate\ntest once", "#D8F3DC"),
        (7.2, "Error\nanalysis", LIGHT),
        (9.5, "SHAP\nexplain", "#D8F3DC"),
        (11.8, "Save\nreports/", "#D8F3DC"),
    ]
    for x, text, fc in steps:
        _box(ax, x, 2.8, 2.0, 2.2, text, fc=fc, ec=TEAL, fontsize=11, weight="bold")
    for i in range(len(steps) - 1):
        _arrow(ax, steps[i][0] + 2.0, 3.9, steps[i + 1][0] - 0.05, 3.9)
    _box(ax, 0.5, 0.4, 12.5, 1.8, "No retrain • No tuning • No test-set selection • Adaptive learning deferred to NB09", WARN, GOLD, 12, "bold")
    path = OUT / "v09_notebook08_flow.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    fig_progress()
    fig_test_metrics()
    fig_shap_top()
    fig_limitations()
    fig_flow()
    print(f"All figures under {OUT}")


if __name__ == "__main__":
    main()
