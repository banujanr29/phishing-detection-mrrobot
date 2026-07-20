"""Generate clear, readable milestone diagrams for Project Report v04."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v04"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.labelsize": 13,
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.35,
    }
)

TEAL = "#2F4F4F"
ACCENT = "#1F6F6F"
LIGHT = "#E8F1F1"
WARN = "#B8860B"
REJECT = "#8B3A3A"
OK = "#2E7D32"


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


def fig_pipeline_freeze():
    fig, ax = plt.subplots(figsize=(12.5, 7.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "URL Research Pipeline — Freeze Status (Milestone v04)",
        fontweight="bold",
        color=TEAL,
        pad=14,
    )

    stages = [
        (0.4, 5.2, "01 Dataset\nStudy\nFROZEN", OK),
        (2.7, 5.2, "02 Preprocessing\nMaster Dataset\nFROZEN", OK),
        (5.0, 5.2, "03 EDA\nRQ1–RQ10\nFROZEN", OK),
        (7.3, 5.2, "Feature Catalog v2\n18 Approved\nFROZEN", OK),
        (9.6, 5.2, "FE Design Spec\nArchitecture\nFROZEN", OK),
    ]
    for x, y, text, color in stages:
        _box(ax, x, y, 2.0, 1.6, text, fc="#F4FBF4", ec=color, fontsize=10, weight="bold")

    for i in range(len(stages) - 1):
        x0 = stages[i][0] + 2.0
        x1 = stages[i + 1][0]
        _arrow(ax, x0 + 0.05, 6.0, x1 - 0.05, 6.0)

    _box(
        ax,
        3.5,
        2.6,
        5.5,
        1.5,
        "04 Feature Engineering\nPENDING IMPLEMENTATION\n(url_features_v1.csv)",
        fc="#FFF8E7",
        ec=WARN,
        fontsize=12,
        weight="bold",
    )
    _arrow(ax, 10.6, 5.2, 6.25, 4.15)

    _box(
        ax,
        0.8,
        0.5,
        4.8,
        1.4,
        "Next: Feature Analysis & Selection\n(Notebook 05 preparation)\nThen baseline model training",
        fc=LIGHT,
        ec=TEAL,
        fontsize=11,
    )
    _box(
        ax,
        6.5,
        0.5,
        5.2,
        1.4,
        "Rule: No new features without\nupdating Feature Catalog v2\nIdentity cols never predictive",
        fc="#FFF5F5",
        ec=REJECT,
        fontsize=11,
    )
    _arrow(ax, 6.25, 2.6, 3.2, 1.95)

    fig.savefig(OUT / "v04_pipeline_freeze_status.png")
    plt.close(fig)


def fig_catalog_decisions():
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    categories = ["Lexical", "Domain", "Path", "Keyword", "Statistical", "Metadata\n(pred.)", "External"]
    approved = [7, 1, 0, 8, 2, 0, 0]
    evaluate = [5, 4, 5, 2, 4, 0, 0]
    rejected = [1, 0, 0, 0, 0, 4, 9]

    x = range(len(categories))
    width = 0.26
    bars1 = ax.bar([i - width for i in x], approved, width, label="Approved (18)", color=OK)
    bars2 = ax.bar(list(x), evaluate, width, label="Evaluate Later (20)", color=WARN)
    bars3 = ax.bar([i + width for i in x], rejected, width, label="Rejected (14)", color=REJECT)

    for bars in (bars1, bars2, bars3):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    h + 0.15,
                    str(int(h)),
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                )

    ax.set_xticks(list(x))
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylabel("Feature count", fontsize=13)
    ax.set_ylim(0, 11)
    ax.set_title(
        "Feature Catalog v2 — Decision Counts by Category",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    ax.legend(loc="upper right", fontsize=11, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.5,
        -0.16,
        "Totals: 18 Approved  |  20 Evaluate Later  |  14 Rejected   (Notebook 04 implements Approved only)",
        transform=ax.transAxes,
        ha="center",
        fontsize=11,
        color="#333333",
    )
    fig.savefig(OUT / "v04_catalog_decision_counts.png")
    plt.close(fig)


def fig_extractor_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 7.5))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title(
        "Notebook 04 FeatureExtractor Architecture (Primary + Future)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    _box(ax, 3.8, 6.2, 4.6, 0.9, "FeatureExtractor (orchestrator)", fc="#DCECEC", ec=TEAL, fontsize=12, weight="bold")

    modules = [
        (0.4, 4.4, "LexicalFeatureExtractor\n7 Approved features", OK),
        (3.3, 4.4, "DomainFeatureExtractor\n1 Approved feature", OK),
        (6.2, 4.4, "KeywordFeatureExtractor\n8 Approved features", OK),
        (9.1, 4.4, "StatisticalFeatureExtractor\n2 Approved features", OK),
    ]
    for x, y, text, color in modules:
        _box(ax, x, y, 2.7, 1.2, text, fc="#F4FBF4", ec=color, fontsize=10, weight="bold")
        _arrow(ax, 6.1, 6.2, x + 1.35, 5.65)

    _box(
        ax,
        2.5,
        2.5,
        7.2,
        1.1,
        "Primary implementation for Notebook 04  —  Path features = 0 Approved",
        fc=LIGHT,
        ec=TEAL,
        fontsize=11,
        weight="bold",
    )

    _box(
        ax,
        2.5,
        0.6,
        7.2,
        1.4,
        "Future Extension Modules\nPathFeatureExtractor (RESERVED)\nIntentionally omitted from Notebook 04; extensible if Catalog promotes path features",
        fc="#FFF8E7",
        ec=WARN,
        fontsize=11,
    )
    _arrow(ax, 6.1, 2.5, 6.1, 2.05)

    fig.savefig(OUT / "v04_extractor_architecture.png")
    plt.close(fig)


def fig_feature_matrix_layout():
    fig, ax = plt.subplots(figsize=(12.0, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title(
        "url_features_v1.csv — Identity vs Model Feature Columns",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    _box(
        ax,
        0.5,
        3.6,
        4.8,
        2.2,
        "Identity Columns (3)\n\nurl\nlabel\nsource\n\nPurpose: audit, joins, traceability\nNOT model inputs",
        fc="#FFF5F5",
        ec=REJECT,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        6.2,
        3.2,
        5.3,
        2.6,
        "Model Feature Columns (18)\n\nLexical (7) + Domain (1)\nKeywords (8) + Statistical (2)\n\nOnly Catalog v2 Approved set\nPredictive inputs for modelling",
        fc="#F4FBF4",
        ec=OK,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        1.5,
        0.6,
        9.0,
        1.8,
        "Expected shape ≈ 1,064,586 rows × 21 columns\nProtocol metadata (submission_time, verification_time, target, rank)\nmay live in an audit join — not in the model feature matrix\nVersioning: url_features_v1 → v2 → v3 for reproducibility",
        fc=LIGHT,
        ec=TEAL,
        fontsize=11,
    )
    fig.savefig(OUT / "v04_feature_matrix_layout.png")
    plt.close(fig)


def fig_quality_and_n05_pipelines():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.0))
    for ax in axes:
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 8)
        ax.axis("off")

    axes[0].set_title("Notebook 04 Quality Gate", fontweight="bold", color=TEAL, pad=10)
    steps_left = [
        "Feature Extraction",
        "Feature Validation",
        "Feature Statistics",
        "Distribution Verification",
        "Export (url_features_v1.csv)",
    ]
    y = 6.8
    for i, step in enumerate(steps_left):
        _box(axes[0], 0.7, y - 0.55, 4.6, 0.9, step, fc=LIGHT if i < 4 else "#F4FBF4", ec=TEAL, fontsize=11, weight="bold")
        if i < len(steps_left) - 1:
            _arrow(axes[0], 3.0, y - 0.55, 3.0, y - 0.85)
        y -= 1.35
    axes[0].text(
        3.0,
        0.35,
        "Checks per feature: min, max, mean, std,\nmissing, unique, dtype",
        ha="center",
        fontsize=10,
        color="#333333",
    )

    axes[1].set_title("Notebook 05 Preparation Pipeline", fontweight="bold", color=TEAL, pad=10)
    steps_right = [
        "Feature Matrix",
        "Quality Verification",
        "Correlation Analysis",
        "Redundancy Detection",
        "Mutual Information",
        "Model-based Importance",
        "Feature Selection",
        "Final Training Dataset",
    ]
    y = 7.2
    for i, step in enumerate(steps_right):
        _box(
            axes[1],
            0.55,
            y - 0.42,
            4.9,
            0.68,
            step,
            fc="#FFF8E7" if i == 0 else LIGHT,
            ec=TEAL,
            fontsize=10,
            weight="bold",
        )
        if i < len(steps_right) - 1:
            _arrow(axes[1], 3.0, y - 0.42, 3.0, y - 0.62)
        y -= 0.88

    fig.suptitle(
        "Feature Quality Verification and Notebook 05 Selection Flow",
        fontsize=15,
        fontweight="bold",
        color=TEAL,
        y=0.98,
    )
    fig.savefig(OUT / "v04_quality_and_selection_pipelines.png")
    plt.close(fig)


def main() -> None:
    fig_pipeline_freeze()
    fig_catalog_decisions()
    fig_extractor_architecture()
    fig_feature_matrix_layout()
    fig_quality_and_n05_pipelines()
    print(f"Wrote figures to {OUT}")
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
