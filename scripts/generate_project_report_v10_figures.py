"""Generate clear milestone diagrams for Project Report v10 (Adaptive Backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v10"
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
BLUE = "#E3F2FD"
PURPLE = "#F3E5F5"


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
    fig, ax = plt.subplots(figsize=(15.0, 6.4))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.set_title(
        "Research Progress — Milestone v10 (Adaptive Backend Foundation)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    stages = [
        (0.25, "NB01–08\nStatic URL\npipeline", LIGHT, TEAL),
        (2.85, "Champion\nLightGBM\n+ SHAP", "#D8F3DC", OK),
        (5.45, "Adaptive\nmodules\n+ tests", "#D8F3DC", OK),
        (8.05, "Pipeline\norchestration\ncomplete", "#D8F3DC", OK),
        (10.65, "NB09\nexperiment\npending", WARN, GOLD),
        (12.9, "FastAPI\n+ UI\nlater", WARN, GOLD),
    ]
    for x, text, fc, ec in stages:
        _box(ax, x, 2.4, 2.35, 2.5, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    for i in range(len(stages) - 1):
        _arrow(ax, stages[i][0] + 2.35, 3.65, stages[i + 1][0] - 0.05, 3.65)
    _box(
        ax,
        0.4,
        0.35,
        14.2,
        1.55,
        "v10 closes the adaptive software foundation (105 unit tests). "
        "Research experiment Notebook 09 and serving stack remain next.",
        fc=SOFT,
        fontsize=11,
    )
    fig.savefig(OUT / "v10_progress_timeline.png")
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(14.5, 9.0))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 9.0)
    ax.axis("off")
    ax.set_title(
        "Adaptive Package Architecture — Independent Modules + Orchestrator",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    _box(ax, 4.0, 7.5, 6.5, 1.1, "AdaptiveLearningPipeline\n(orchestration only)", fc="#D8F3DC", ec=OK, fontsize=12, weight="bold")

    layers = [
        (0.4, 5.5, "Ingest", [("PredictionLogger", BLUE), ("VerificationService", BLUE)]),
        (5.0, 5.5, "Memory", [("AdaptiveDataset", LIGHT), ("SlidingWindow", LIGHT)]),
        (9.6, 5.5, "Signals", [("PSICalculator", PURPLE), ("KSTestCalculator", PURPLE)]),
        (0.4, 3.2, "Decision", [("PerformanceMonitor", WARN), ("DriftDetector", WARN)]),
        (5.0, 3.2, "Update", [("RetrainingEngine", "#D8F3DC"), ("ModelComparator", "#D8F3DC")]),
        (9.6, 3.2, "Deploy", [("VersionManager", "#D8F3DC"), ("config / models", LIGHT)]),
    ]
    for x, y, title, items in layers:
        ax.text(x + 2.0, y + 1.55, title, ha="center", fontsize=11, fontweight="bold", color=ACCENT)
        for i, (name, fc) in enumerate(items):
            _box(ax, x, y - i * 1.15, 4.0, 1.0, name, fc=fc, fontsize=11, weight="bold")

    _box(
        ax,
        0.5,
        0.25,
        13.5,
        1.2,
        "Business logic stays inside modules. Notebooks / FastAPI only call the pipeline.\n"
        "No PSI/KS/retrain math is duplicated in the orchestrator.",
        fc=SOFT,
        fontsize=11,
    )
    fig.savefig(OUT / "v10_adaptive_architecture.png")
    plt.close(fig)


def fig_cycle_flow():
    fig, ax = plt.subplots(figsize=(12.5, 14.0))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 14.0)
    ax.axis("off")
    ax.set_title(
        "Adaptive Cycle Workflow (evaluate_adaptive_cycle)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    steps = [
        (10.8, "PredictionLogger\nprocess_prediction()", BLUE),
        (9.5, "Verification +\nAdaptiveDataset +\nSlidingWindow", LIGHT),
        (8.0, "Window full?\n(WINDOW_SIZE=500)", WARN),
        (6.5, "DriftDetector\nPSI ∧ KS ∧ Performance", PURPLE),
        (5.0, "Retraining recommended?", WARN),
        (3.5, "RetrainingEngine\ntrain from scratch", "#D8F3DC"),
        (2.0, "ModelComparator\nF1 candidate > current?", LIGHT),
        (0.5, "VersionManager\natomic promote +\nbaseline archive", "#D8F3DC"),
    ]
    for y, text, fc in steps:
        _box(ax, 3.2, y, 6.1, 1.15, text, fc=fc, fontsize=11, weight="bold")
    for i in range(len(steps) - 1):
        _arrow(ax, 6.25, steps[i][0], 6.25, steps[i + 1][0] + 1.15)

    _box(ax, 0.3, 8.0, 2.6, 1.0, "No →\nreturn status", fc=WARN, fontsize=10, weight="bold")
    _arrow(ax, 3.2, 8.55, 2.9, 8.55)
    _box(ax, 9.6, 5.0, 2.6, 1.0, "No →\ndrift summary", fc=WARN, fontsize=10, weight="bold")
    _arrow(ax, 9.3, 5.55, 9.6, 5.55)
    _box(ax, 9.6, 2.0, 2.6, 1.0, "No →\nkeep deployed", fc=WARN, fontsize=10, weight="bold")
    _arrow(ax, 9.3, 2.55, 9.6, 2.55)

    fig.savefig(OUT / "v10_adaptive_cycle_flow.png")
    plt.close(fig)


def fig_drift_rule():
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.set_title(
        "Drift Decision Rule — Conjunctive Adaptive Trigger",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    _box(ax, 0.5, 4.4, 3.6, 1.6, "PSI\ndrifted_features > 0\n(threshold ≥ 0.25)", fc=PURPLE, fontsize=11, weight="bold")
    _box(ax, 4.95, 4.4, 3.6, 1.6, "KS\nsignificant_features > 0\n(p < 0.05)", fc=PURPLE, fontsize=11, weight="bold")
    _box(ax, 9.4, 4.4, 3.6, 1.6, "Performance\nF1 drop ≥ 0.05", fc=WARN, fontsize=11, weight="bold")
    ax.text(4.3, 5.1, "AND", ha="center", fontsize=14, fontweight="bold", color=TEAL)
    ax.text(8.75, 5.1, "AND", ha="center", fontsize=14, fontweight="bold", color=TEAL)
    _arrow(ax, 6.75, 4.4, 6.75, 3.35)
    _box(
        ax,
        3.2,
        1.7,
        7.1,
        1.5,
        "drift_detected = True\n→ Adaptive retraining recommended",
        fc="#D8F3DC",
        ec=OK,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        0.5,
        0.25,
        12.5,
        1.15,
        "Any single signal alone is insufficient. This reduces false adaptive updates under coupling/ceiling effects.",
        fc=SOFT,
        fontsize=11,
    )
    fig.savefig(OUT / "v10_drift_decision_rule.png")
    plt.close(fig)


def fig_version_layout():
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "VersionManager Storage Layout & Atomic Promotion",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    _box(
        ax,
        0.4,
        3.6,
        6.0,
        3.0,
        "models/deployed/\n\ncurrent_model.joblib\nmetadata.json\nbaseline_distribution.csv\nbaseline_v1.x.csv",
        fc=BLUE,
        fontsize=11,
        weight="bold",
    )
    _box(
        ax,
        7.1,
        3.6,
        6.0,
        3.0,
        "models/archive/\n\nmodel_v1.0.joblib\nmetadata_v1.0.json\nbaseline_v1.0.csv",
        fc=LIGHT,
        fontsize=11,
        weight="bold",
    )
    _box(
        ax,
        0.4,
        0.35,
        12.7,
        2.8,
        "Atomic promote order\n"
        "1) Stage model  2) Stage metadata  3) Stage baseline\n"
        "4) Archive previous  5) Replace current (metadata last = commit)\n"
        "Failure before replace → live deployment unchanged",
        fc=SOFT,
        fontsize=11,
        weight="bold",
    )
    fig.savefig(OUT / "v10_version_storage.png")
    plt.close(fig)


def fig_test_coverage():
    fig, ax = plt.subplots(figsize=(12.5, 7.0))
    modules = [
        "Prediction / Verify",
        "Sliding Window",
        "PSI",
        "KS",
        "Performance",
        "DriftDetector",
        "Retraining",
        "Comparator",
        "VersionManager",
        "Pipeline orch.",
    ]
    # Approximate counts from the suite composition (total 105)
    counts = [25, 11, 10, 9, 8, 9, 7, 5, 9, 12]
    colors = [OK if c >= 8 else ACCENT for c in counts]
    y = range(len(modules))
    ax.barh(list(y), counts, color=colors, edgecolor=TEAL, height=0.7)
    ax.set_yticks(list(y))
    ax.set_yticklabels(modules, fontsize=11)
    ax.set_xlabel("Unit / integration tests (approx. by area)", fontsize=12)
    ax.set_title("Adaptive Backend Test Coverage by Component (Total = 105)", fontweight="bold", color=TEAL)
    ax.set_xlim(0, max(counts) + 6)
    for i, c in enumerate(counts):
        ax.text(c + 0.3, i, str(c), va="center", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.invert_yaxis()
    fig.savefig(OUT / "v10_test_coverage.png")
    plt.close(fig)


def fig_gap_next():
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.set_title(
        "Milestone Boundary — Complete vs Remaining Toward Final Goal",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    _box(
        ax,
        0.4,
        2.2,
        6.1,
        4.2,
        "COMPLETE (v10)\n\n"
        "• Adaptive module suite\n"
        "• Drift AND-gate\n"
        "• Retrain / compare / promote\n"
        "• Atomic VersionManager\n"
        "• Pipeline orchestration\n"
        "• 105 passing tests",
        fc="#D8F3DC",
        ec=OK,
        fontsize=11,
        weight="bold",
    )
    _box(
        ax,
        7.0,
        2.2,
        6.1,
        4.2,
        "REMAINING\n\n"
        "• Notebook 09 experiment\n"
        "• Champion → deployed bootstrap\n"
        "• Adaptive evaluation reports\n"
        "• FastAPI + React\n"
        "• Persistence beyond memory\n"
        "• Dissertation synthesis",
        fc=WARN,
        ec=GOLD,
        fontsize=11,
        weight="bold",
    )
    _box(
        ax,
        0.4,
        0.3,
        12.7,
        1.5,
        "Do not start FastAPI until NB09 proves the adaptive loop on real ML artefacts.",
        fc=SOFT,
        fontsize=12,
        weight="bold",
    )
    fig.savefig(OUT / "v10_complete_vs_remaining.png")
    plt.close(fig)


def main() -> None:
    fig_progress()
    fig_architecture()
    fig_cycle_flow()
    fig_drift_rule()
    fig_version_layout()
    fig_test_coverage()
    fig_gap_next()
    print(f"Wrote figures -> {OUT}")


if __name__ == "__main__":
    main()
