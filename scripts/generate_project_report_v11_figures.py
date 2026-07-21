"""Generate clear milestone diagrams for Project Report v11 (PhiUSIIL RCA)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v11"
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
SOFT = "#F7FBFA"
WARN = "#FFF3CD"
BLUE = "#E3F2FD"
RED = "#FFEBEE"
GREEN = "#E8F5E9"
ORANGE = "#FFF3E0"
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
    fig, ax = plt.subplots(figsize=(15.5, 6.8))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title(
        "Research Progress — Milestone v11 (External Evaluation & Domain-Shift RCA)",
        fontweight="bold",
        pad=14,
    )

    steps = [
        (0.3, "v09\nStatic\npipeline\nclosed", GREEN),
        (2.5, "v10\nAdaptive\nbackend\nfoundation", GREEN),
        (4.7, "PhiUSIIL\ninspection\n+ baseline", BLUE),
        (6.9, "Root-cause\nanalysis\n(labels+FE)", ORANGE),
        (9.1, "Canonicalization\nexperiment\n(PSI/KS)", ORANGE),
        (11.3, "Tranco live\nresolution\npilot", PURPLE),
        (13.5, "Decision:\nFE v2\ncanonicalize", WARN),
    ]
    for x, text, fc in steps:
        _box(ax, x, 2.4, 1.9, 2.8, text, fc=fc, fontsize=10, weight="bold")
    for i in range(len(steps) - 1):
        _arrow(ax, steps[i][0] + 1.9, 3.8, steps[i + 1][0], 3.8)

    _box(
        ax,
        0.3,
        0.35,
        14.9,
        1.5,
        "Freeze before implementation: master + Catalog FE v1 + champion LightGBM unchanged.\n"
        "Next engineering step: official FE v2 canonicalization, then NB04→NB08 regeneration.",
        fc=SOFT,
        fontsize=11,
    )
    fig.savefig(OUT / "v11_progress_timeline.png")
    plt.close(fig)


def fig_investigation_flow():
    fig, ax = plt.subplots(figsize=(14.5, 9.0))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 9.0)
    ax.axis("off")
    ax.set_title("Investigation Workflow (Read-only; No Retrain)", fontweight="bold", pad=12)

    _box(ax, 4.5, 7.5, 5.5, 1.0, "Champion LightGBM + Catalog v2 FE\n(NB08 Acc/F1/ROC ≈ 1.0)", fc=GREEN, fontsize=11, weight="bold")
    _arrow(ax, 7.25, 7.5, 7.25, 6.9)

    _box(ax, 1.0, 5.5, 5.2, 1.3, "1. PhiUSIIL baseline\nAcc 0.572 | Rec 1.0 | FP 100,932\nROC-AUC 0.477 | pred≈all phishing", fc=RED, fontsize=10)
    _box(ax, 8.0, 5.5, 5.2, 1.3, "2. Root-cause analysis\nLabel polarity mismatch (UCI)\n+ lexical distribution shift", fc=ORANGE, fontsize=10)
    _arrow(ax, 6.2, 6.15, 8.0, 6.15)

    _box(ax, 1.0, 3.4, 5.2, 1.4, "3. Domain-shift validation\nCanonicalize both corpora\nMean PSI 0.348 → 0.027 (−92%)", fc=BLUE, fontsize=10)
    _box(ax, 8.0, 3.4, 5.2, 1.4, "4. Tranco resolve pilot (n=100)\nSuccess 68% | mean 2.94 s/domain\nFull set ~15 h @ 50 workers", fc=PURPLE, fontsize=10)
    _arrow(ax, 3.6, 5.5, 3.6, 4.8)
    _arrow(ax, 10.6, 5.5, 10.6, 4.8)

    _box(
        ax,
        2.5,
        1.0,
        9.5,
        1.8,
        "Architectural decision\n"
        "Official FE v2 canonicalization (not NB02 master rewrite)\n"
        "Keep master/EDA; regenerate NB04→NB08; adaptive inherits via FE callers\n"
        "Live Tranco enrichment = optional offline experiment only",
        fc=WARN,
        fontsize=11,
        weight="bold",
    )
    _arrow(ax, 3.6, 3.4, 5.5, 2.8)
    _arrow(ax, 10.6, 3.4, 9.0, 2.8)

    fig.savefig(OUT / "v11_investigation_workflow.png")
    plt.close(fig)


def fig_label_polarity():
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("Finding 1 — Label Polarity Mismatch", fontweight="bold", pad=12)

    _box(ax, 0.5, 3.2, 5.5, 2.4, "Project / Training convention\n\n0 = Legitimate (Tranco)\n1 = Phishing (PhishTank)\n\nTrain phishing rate ≈ 6.1%", fc=GREEN, fontsize=12, weight="bold")
    _box(ax, 7.5, 3.2, 5.5, 2.4, "PhiUSIIL (UCI official)\n\n0 = Phishing\n1 = Legitimate\n\nRaw label=1 count = 134,850", fc=RED, fontsize=12, weight="bold")
    _box(
        ax,
        0.5,
        0.4,
        12.5,
        2.2,
        "Remap for project metrics:  y_project = 1 − label_phiusiil\n"
        "Naive evaluation treated Phi labels as project polarity → inverted confusion reading.\n"
        "Evidence: UCI dataset page + URL spot-checks (universities as raw 1; brand lookalikes as raw 0).",
        fc=WARN,
        fontsize=11,
    )
    fig.savefig(OUT / "v11_label_polarity.png")
    plt.close(fig)


def fig_metrics_panels():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8))
    fig.suptitle("Corrected-Label Metrics: Raw vs Canonical PhiUSIIL Scoring", fontweight="bold", y=1.02)

    scenarios = [
        ("Raw URLs\n(naive polarity*)", [0.572, 0.573, 1.000, 0.728, 0.477], RED),
        ("Raw URLs\n(corrected polarity)", [0.428, 0.428, 1.000, 0.599, 0.523], ORANGE),
        ("Canonical URLs\n(corrected polarity)", [0.709, 1.000, 0.320, 0.484, 0.840], GREEN),
    ]
    # Note: first panel shows published naive metrics for completeness
    metrics = ["Acc", "Prec", "Rec", "F1", "ROC"]
    x = np.arange(len(metrics))
    width = 0.65

    for ax, (title, vals, color) in zip(axes, scenarios):
        bars = ax.bar(x, vals, width=width, color=color, edgecolor=TEAL, linewidth=1.2)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=12)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1)
        ax.grid(axis="y", alpha=0.35)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].text(0.5, -0.22, "*published baseline used inverted polarity", transform=axes[0].transAxes, ha="center", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(OUT / "v11_metrics_comparison.png")
    plt.close(fig)


def fig_format_and_psi():
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2))
    fig.suptitle("Finding 2 — Representation Mismatch and PSI Reduction", fontweight="bold", y=1.02)

    # Left: format gaps
    ax = axes[0]
    traits = ["protocol", "www", "subdomain\nmarker", "path", "query"]
    train = [6.1, 0.3, 14.8, 4.0, 1.0]
    phi = [100.0, 74.9, 94.1, 11.6, 2.6]
    y = np.arange(len(traits))
    h = 0.35
    ax.barh(y - h / 2, train, height=h, label="Train", color="#4C78A8", edgecolor=TEAL)
    ax.barh(y + h / 2, phi, height=h, label="PhiUSIIL", color="#F58518", edgecolor=TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels(traits, fontsize=11)
    ax.set_xlabel("Percentage of URLs (%)", fontsize=12)
    ax.set_xlim(0, 115)
    ax.set_title("URL structure rates", fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(axis="x", alpha=0.35)
    for i, (a, b) in enumerate(zip(train, phi)):
        ax.text(a + 1.5, i - h / 2, f"{a:.1f}", va="center", fontsize=9)
        ax.text(min(b + 1.5, 108), i + h / 2, f"{b:.1f}", va="center", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: PSI before/after
    ax = axes[1]
    labels = ["Mean PSI", "Max PSI", "Significant\nPSI count"]
    before = [0.348, 5.020, 2]
    after = [0.027, 0.322, 1]
    # Scale count separately visually by plotting two groups
    x = np.arange(2)
    width = 0.35
    b1 = ax.bar(x - width / 2, before[:2], width, label="Raw", color="#E45756", edgecolor=TEAL)
    b2 = ax.bar(x + width / 2, after[:2], width, label="Canonical", color="#54A24B", edgecolor=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(labels[:2], fontsize=12)
    ax.set_ylabel("PSI value", fontsize=12)
    ax.set_title("Feature PSI before vs after canonicalize", fontweight="bold", pad=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.35)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.text(0.5, -0.18, "Significant PSI features: 2 → 1  |  Mean PSI reduction: 92.3%", transform=ax.transAxes, ha="center", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "v11_format_and_psi.png")
    plt.close(fig)


def fig_confusion_shift():
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8))
    fig.suptitle("Corrected Confusion Mass: Raw vs Canonical Inference", fontweight="bold")

    cms = [
        ("Raw (corrected polarity)", np.array([[0, 134850], [13, 100932]]), "FP flood"),
        ("Canonical (corrected polarity)", np.array([[134850, 0], [68690, 32255]]), "FN residual"),
    ]
    for ax, (title, cm, note) in zip(axes, cms):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"], fontsize=12)
        ax.set_yticks([0, 1], ["True 0", "True 1"], fontsize=12)
        ax.set_title(f"{title}\n({note})", fontsize=12, fontweight="bold")
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                ax.text(j, i, f"{val:,}", ha="center", va="center", fontsize=14, fontweight="bold", color="#111111" if cm[i, j] < cm.max() / 2 else "white")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(OUT / "v11_confusion_raw_vs_canonical.png")
    plt.close(fig)


def fig_tranco_practicality():
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0))
    fig.suptitle("Tranco Live URL Enrichment — Practicality Pilot (n=100)", fontweight="bold", y=1.02)

    ax = axes[0]
    labels = ["Success", "DNS fail", "Timeout", "HTTP 403", "Other HTTP"]
    sizes = [68, 11, 7, 8, 6]
    colors = ["#54A24B", "#E45756", "#F58518", "#B279A2", "#72B7B2"]
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 11},
        pctdistance=0.7,
        wedgeprops={"linewidth": 1.2, "edgecolor": "white"},
    )
    for t in autotexts:
        t.set_fontweight("bold")
    ax.set_title("Outcome mix", fontweight="bold", pad=10)

    ax = axes[1]
    scales = ["1k", "10k", "Full\n798,749"]
    seq = [49 / 60, 8.16, 27.17 * 24]  # hours
    w10 = [5.6 / 60, 56.3 / 60, 3.12 * 24]
    w25 = [2.3 / 60, 22.5 / 60, 1.25 * 24]
    w50 = [1.1 / 60, 11.3 / 60, 15.0]
    x = np.arange(len(scales))
    width = 0.2
    ax.bar(x - 1.5 * width, seq, width, label="Sequential", color="#E45756")
    ax.bar(x - 0.5 * width, w10, width, label="10 workers", color="#F58518")
    ax.bar(x + 0.5 * width, w25, width, label="25 workers", color="#4C78A8")
    ax.bar(x + 1.5 * width, w50, width, label="50 workers", color="#54A24B")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(scales, fontsize=12)
    ax.set_ylabel("Estimated hours (log scale)", fontsize=12)
    ax.set_title("Extrapolated runtime", fontweight="bold", pad=10)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(axis="y", alpha=0.35, which="both")
    ax.text(0.5, -0.2, "Mean 2.94 s/domain | ~1,225 domains/h sequential | ~53k/h @ 50 workers", transform=ax.transAxes, ha="center", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "v11_tranco_practicality.png")
    plt.close(fig)


def fig_migration_decision():
    fig, ax = plt.subplots(figsize=(14.8, 8.2))
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title("Recommended Migration — Official FE v2 Canonicalization", fontweight="bold", pad=12)

    _box(ax, 0.4, 6.4, 3.2, 1.4, "KEEP\nNB01–NB03\nMaster v1.0.0\nEDA (raw forms)", fc=GREEN, fontsize=11, weight="bold")
    _box(ax, 4.0, 6.4, 3.2, 1.4, "CHANGE\nFE normalize_url\nextract_features_*\nurl_features_v2", fc=ORANGE, fontsize=11, weight="bold")
    _box(ax, 7.6, 6.4, 3.2, 1.4, "REGENERATE\nNB04 → NB08\nML splits\nChampion bundle", fc=BLUE, fontsize=11, weight="bold")
    _box(ax, 11.2, 6.4, 3.2, 1.4, "THEN\nPhiUSIIL re-eval\nAdaptive on v2\nAblate vs v1", fc=PURPLE, fontsize=11, weight="bold")
    _arrow(ax, 3.6, 7.1, 4.0, 7.1)
    _arrow(ax, 7.2, 7.1, 7.6, 7.1)
    _arrow(ax, 10.8, 7.1, 11.2, 7.1)

    _box(
        ax,
        0.4,
        3.6,
        6.8,
        2.2,
        "NOT recommended\n• Rewrite master in NB02 (destroys protocol-preserving science)\n"
        "• Experiment-only forever (weak for external-validity claims)\n"
        "• Live Tranco enrichment as blocking preprocess",
        fc=RED,
        fontsize=11,
    )
    _box(
        ax,
        7.6,
        3.6,
        6.8,
        2.2,
        "Recommended\n• Deterministic FE canonicalization (official v2)\n"
        "• Keep v1 artefacts as Baseline A ablation\n"
        "• Adaptive inherits via FE callers + refreshed baselines",
        fc=GREEN,
        fontsize=11,
    )

    _box(
        ax,
        0.4,
        0.5,
        14.0,
        2.5,
        "Both causes remain in the research narrative\n"
        "A — Representation mismatch: primary driver of raw FP flood / near-universal phishing predictions\n"
        "B — Residual lexical/host shift: after canonicalize, recall ≈ 0.32 and domain_length PSI still significant\n"
        "⇒ Canonicalize officially, then use adaptive learning for residual OOD gap",
        fc=WARN,
        fontsize=11,
        weight="bold",
    )
    fig.savefig(OUT / "v11_migration_decision.png")
    plt.close(fig)


def fig_residual_features():
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    # Top residual PSI after canonicalize
    feats = [
        "domain_length",
        "keyword_hit_count",
        "kw_login",
        "alpha_ratio",
        "digit_ratio",
        "has_at_symbol",
        "num_dots",
        "num_hyphens",
    ]
    psi = [0.322, 0.032, 0.031, 0.020, 0.016, 0.016, 0.010, 0.010]
    colors = ["#E45756" if p >= 0.25 else "#F58518" if p >= 0.10 else "#54A24B" for p in psi]
    y = np.arange(len(feats))
    ax.barh(y, psi, color=colors, edgecolor=TEAL, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(feats, fontsize=12)
    ax.invert_yaxis()
    ax.axvline(0.10, color="#888888", linestyle="--", linewidth=1.2, label="Moderate 0.10")
    ax.axvline(0.25, color="#C62828", linestyle="--", linewidth=1.2, label="Significant 0.25")
    ax.set_xlabel("PSI after canonicalization", fontsize=12)
    ax.set_title("Residual Feature Shift (Canonical Train vs Canonical PhiUSIIL)", fontweight="bold", pad=12)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(axis="x", alpha=0.35)
    for i, p in enumerate(psi):
        ax.text(p + 0.005, i, f"{p:.3f}", va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 0.42)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "v11_residual_psi_rank.png")
    plt.close(fig)


def main() -> None:
    fig_progress()
    fig_investigation_flow()
    fig_label_polarity()
    fig_metrics_panels()
    fig_format_and_psi()
    fig_confusion_shift()
    fig_tranco_practicality()
    fig_migration_decision()
    fig_residual_features()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
