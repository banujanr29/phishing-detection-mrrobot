"""Generate clear, readable milestone diagrams for Project Report v05."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v05"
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
OK = "#2E7D32"
WARN = "#B8860B"
LIGHT = "#E8F1F1"
REJECT = "#8B3A3A"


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


def fig_package_architecture():
    fig, ax = plt.subplots(figsize=(12.5, 8.0))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 8.0)
    ax.axis("off")
    ax.set_title(
        "Feature Engineering Package Architecture (Milestone v05)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    _box(ax, 3.5, 7.0, 5.5, 0.7, "constants.py  |  Catalog v2 schema lock (18 features)", fc="#DCECEC", ec=TEAL, fontsize=11, weight="bold")
    _box(ax, 3.5, 6.0, 5.5, 0.7, "utils.py  |  Shared helpers (scheme, host, IP, safe_divide)", fc=LIGHT, ec=TEAL, fontsize=11, weight="bold")

    modules = [
        (0.3, 4.2, "lexical.py\n7 features", OK),
        (3.3, 4.2, "domain.py\n1 feature", OK),
        (6.3, 4.2, "keyword.py\n8 features", OK),
        (9.3, 4.2, "statistical.py\n2 features", OK),
    ]
    for x, y, text, color in modules:
        _box(ax, x, y, 2.8, 1.2, text, fc="#F4FBF4", ec=color, fontsize=11, weight="bold")
        _arrow(ax, 6.25, 6.0, x + 1.4, 5.45)

    _box(ax, 2.5, 2.5, 7.5, 1.0, "pipeline.py  |  Lexical → Domain → Keyword → Statistical  (fail-fast)", fc="#FFF8E7", ec=WARN, fontsize=11, weight="bold")
    for x, _, _, _ in modules:
        _arrow(ax, x + 1.4, 4.2, 6.25, 3.55)

    _box(ax, 2.5, 1.0, 7.5, 1.0, "validator.py  |  Schema · dtypes · ranges · cross-checks  (quality gate only)", fc="#F4FBF4", ec=OK, fontsize=11, weight="bold")
    _arrow(ax, 6.25, 2.5, 6.25, 2.05)

    ax.text(
        6.25,
        0.35,
        "Path extractor omitted  |  Identity columns excluded from model inputs  |  Offline · deterministic · reusable",
        ha="center",
        fontsize=10,
        color="#333333",
    )
    fig.savefig(OUT / "v05_package_architecture.png")
    plt.close(fig)


def fig_approved_feature_set():
    fig, ax = plt.subplots(figsize=(12.0, 6.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title(
        "Catalog v2 Approved Feature Set Implemented in Code (18)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    blocks = [
        (0.4, 3.8, 2.7, 2.4, "Lexical (7)\n\nurl_length\nnum_dots\nnum_digits\nnum_hyphens\nnum_underscores\nhas_at_symbol\nhas_ip_address", OK),
        (3.3, 4.4, 2.5, 1.8, "Domain (1)\n\ndomain_length", OK),
        (6.0, 3.5, 2.8, 2.7, "Keyword (8)\n\nkw_login … kw_password\nkeyword_hit_count\n(CORE_KEYWORDS)", OK),
        (9.1, 4.2, 2.5, 2.0, "Statistical (2)\n\ndigit_ratio\nalpha_ratio", OK),
    ]
    for x, y, w, h, text, color in blocks:
        _box(ax, x, y, w, h, text, fc="#F4FBF4", ec=color, fontsize=10, weight="bold")

    _box(
        ax,
        1.5,
        0.6,
        9.0,
        2.2,
        "Identity (audit only, not predictors)\nurl · label · source\n\nExpected matrix: ≈ 1,064,586 × 21\nurl_features_v1.csv  (Notebook 04 export pending)",
        fc=LIGHT,
        ec=TEAL,
        fontsize=11,
        weight="bold",
    )
    fig.savefig(OUT / "v05_approved_feature_set.png")
    plt.close(fig)


def fig_pipeline_flow():
    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title(
        "Notebook 04 Ready Orchestration Flow (Fail-Fast)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    steps = [
        (3.5, 6.4, "URL input (preprocessing-valid)"),
        (3.5, 5.3, "LexicalFeatureExtractor"),
        (3.5, 4.2, "DomainFeatureExtractor"),
        (3.5, 3.1, "KeywordFeatureExtractor"),
        (3.5, 2.0, "StatisticalFeatureExtractor\n(reuses lexical outputs)"),
        (3.5, 0.7, "Ordered 18-feature vector\n(+ optional validator)"),
    ]
    for i, (x, y, text) in enumerate(steps):
        color = OK if i == len(steps) - 1 else TEAL
        fc = "#F4FBF4" if i == len(steps) - 1 else LIGHT
        _box(ax, x, y, 4.5, 0.85, text, fc=fc, ec=color, fontsize=11, weight="bold")
        if i < len(steps) - 1:
            _arrow(ax, 5.75, y, 5.75, steps[i + 1][1] + 0.85)

    _box(
        ax,
        8.3,
        2.8,
        2.9,
        2.4,
        "Fail-fast\n\nNo try/except\nNo sentinels\nNo partial vectors\nNo skipped rows",
        fc="#FFF5F5",
        ec=REJECT,
        fontsize=10,
        weight="bold",
    )
    fig.savefig(OUT / "v05_pipeline_failfast_flow.png")
    plt.close(fig)


def fig_vv_status():
    fig, ax = plt.subplots(figsize=(12.0, 6.5))
    labels = [
        "Architecture",
        "Feature\nDefinitions",
        "Integration",
        "Code\nQuality",
        "Research\nAlignment",
        "Overall\nCompliance",
    ]
    scores = [9.0, 9.5, 8.5, 8.5, 9.0, 8.7]
    colors = [OK if s >= 9.0 else WARN if s >= 8.0 else REJECT for s in scores]

    bars = ax.bar(range(len(labels)), scores, color=colors, edgecolor=TEAL, linewidth=1.2, width=0.65)
    ax.set_ylim(0, 10.5)
    ax.set_ylabel("Score (/10)", fontsize=13)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_title(
        "V&V Audit Scores — Feature Engineering Package (v05)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    ax.axhline(8.0, color="#888888", linestyle="--", linewidth=1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.2,
            f"{score:.1f}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.text(
        0.5,
        -0.18,
        "Verdict: Package verified and ready to freeze for Notebook 04  |  Critical defects: 0",
        transform=ax.transAxes,
        ha="center",
        fontsize=11,
        color="#333333",
    )
    fig.savefig(OUT / "v05_vv_audit_scores.png")
    plt.close(fig)


def fig_progress_timeline():
    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    ax.set_title(
        "URL Modality Progress — From Report v04 to v05",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    items = [
        (0.3, 3.5, "v04 Frozen\nEDA + Catalog v2\n+ FE Design", OK),
        (3.2, 3.5, "Package scaffold\nconstants · utils\nextractors", OK),
        (6.1, 3.5, "Implement 18\nApproved features\n+ IPv4/IPv6", OK),
        (9.0, 3.5, "validator +\npipeline +\nutils refactor", OK),
    ]
    for i, (x, y, text, color) in enumerate(items):
        _box(ax, x, y, 2.7, 1.6, text, fc="#F4FBF4", ec=color, fontsize=10, weight="bold")
        if i < len(items) - 1:
            _arrow(ax, x + 2.7, y + 0.8, items[i + 1][0], y + 0.8)

    _box(
        ax,
        1.5,
        0.7,
        9.5,
        2.0,
        "NOW: Feature Engineering package FROZEN for Notebook 04\n\nNEXT: Implement 04_feature_engineering.ipynb → url_features_v1.csv\nQuality gates → Feature Analysis / Selection (Notebook 05 prep)",
        fc="#FFF8E7",
        ec=WARN,
        fontsize=11,
        weight="bold",
    )
    fig.savefig(OUT / "v05_progress_timeline.png")
    plt.close(fig)


def main() -> None:
    fig_package_architecture()
    fig_approved_feature_set()
    fig_pipeline_flow()
    fig_vv_status()
    fig_progress_timeline()
    print(f"Wrote figures to {OUT}")
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
