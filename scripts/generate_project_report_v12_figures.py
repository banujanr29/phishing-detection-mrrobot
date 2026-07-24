"""Generate clear milestone diagrams for Project Report v12 (FE v2 → adaptive bootstrap)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v12"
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
LIGHT = "#E8F1F1"
GREEN = "#E8F5E9"
BLUE = "#E3F2FD"
ORANGE = "#FFF3E0"
WARN = "#FFF8E1"
RED = "#FFEBEE"
PURPLE = "#F3E5F5"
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


def fig_progress():
    fig, ax = plt.subplots(figsize=(16.5, 7.2))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "Research Progress — Milestone v12 (FE v2 Implementation → Adaptive Bootstrap)",
        fontweight="bold",
        pad=14,
    )

    steps = [
        (0.25, "v11\nDecision:\nFE v2\napproved", GREEN),
        (2.35, "FE layer\nnormalize_url\n+ fe_v2\ncontract", BLUE),
        (4.45, "NB04–NB05\nfeatures v2\n+ ML splits", BLUE),
        (6.55, "NB06–NB08\nretrain\nXGB champion", ORANGE),
        (8.65, "PhiUSIIL\nre-score\n(FE v2+XGB)", ORANGE),
        (10.75, "Deploy\nv1.0\nbootstrap", PURPLE),
        (12.85, "Adaptive\nframework\naudit", WARN),
        (14.95, "Ready for\nNotebook 09", GREEN),
    ]
    for x, text, fc in steps:
        _box(ax, x, 2.6, 1.9, 3.0, text, fc=fc, fontsize=10, weight="bold")
    for i in range(len(steps) - 1):
        _arrow(ax, steps[i][0] + 1.9, 4.1, steps[i + 1][0], 4.1)

    ax.text(
        8.25,
        1.2,
        "Master URL dataset frozen  |  Catalog v2 (18 features) unchanged  |  Adaptive business logic unchanged",
        ha="center",
        fontsize=11,
        color="#333333",
    )
    fig.savefig(OUT / "v12_progress_timeline.png")
    plt.close(fig)


def fig_fe_architecture():
    fig, ax = plt.subplots(figsize=(14.5, 8.0))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 8.0)
    ax.axis("off")
    ax.set_title(
        "Feature Engineering v2 — Canonicalization in the Shared FE Layer",
        fontweight="bold",
        pad=14,
    )

    _box(ax, 0.4, 5.8, 3.2, 1.5, "Raw URL\n(any scheme / www form)", fc=LIGHT, fontsize=12, weight="bold")
    _box(
        ax,
        4.4,
        5.5,
        5.6,
        2.1,
        "normalize_url()  [FE v2 default]\n• lowercase\n• strip http(s)://\n• strip leading www.\n• keep host / path / query / fragment\n• drop ports & userinfo",
        fc=BLUE,
        fontsize=11,
        weight="bold",
    )
    _box(ax, 10.6, 5.8, 3.4, 1.5, "Catalog v2 extractors\n(18 Approved features)", fc=GREEN, fontsize=12, weight="bold")
    _arrow(ax, 3.6, 6.55, 4.4, 6.55)
    _arrow(ax, 10.0, 6.55, 10.6, 6.55)

    _box(ax, 0.4, 3.0, 4.2, 1.8, "UNCHANGED\nMaster CSV / NB01–NB03\nPreprocessing & EDA", fc=GREEN, fontsize=12, weight="bold")
    _box(ax, 5.1, 3.0, 4.2, 1.8, "CHANGED\nNB04 → url_features_v2.csv\ncontract = fe_v2_canonical", fc=ORANGE, fontsize=12, weight="bold")
    _box(ax, 9.8, 3.0, 4.2, 1.8, "PRESERVED\nurl_features_v1.csv\nFE v1 champion archive", fc=PURPLE, fontsize=12, weight="bold")

    _box(
        ax,
        2.0,
        0.5,
        10.5,
        1.8,
        "Bugfix: ensure_scheme_for_parsing uses leading-scheme detection only\n"
        "(nested https:// in query after strip must not break host parsing)",
        fc=WARN,
        fontsize=12,
        weight="bold",
    )
    fig.savefig(OUT / "v12_fe_v2_architecture.png")
    plt.close(fig)


def fig_regen_pipeline():
    fig, ax = plt.subplots(figsize=(15.5, 6.5))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title(
        "Official Regeneration Path — Notebooks 04 → 08 on FE v2",
        fontweight="bold",
        pad=14,
    )

    steps = [
        (0.3, "NB04\nFeature\nEngineering\nv2", BLUE),
        (3.1, "NB05\nDataset\nPreparation\nML splits", BLUE),
        (5.9, "NB06\nBaseline\nComparison", ORANGE),
        (8.7, "NB07\nHyperparameter\nTuning", ORANGE),
        (11.5, "NB08\nFinal Eval\n+ SHAP", GREEN),
    ]
    for x, text, fc in steps:
        _box(ax, x, 2.8, 2.4, 2.6, text, fc=fc, fontsize=12, weight="bold")
    for i in range(len(steps) - 1):
        _arrow(ax, steps[i][0] + 2.4, 4.1, steps[i + 1][0], 4.1)

    ax.text(
        7.75,
        1.4,
        "Outputs: url_features_v2.csv → datasets/ml/* → models/tuned/XGBoost/model_bundle.joblib",
        ha="center",
        fontsize=12,
        color="#222222",
    )
    ax.text(
        7.75,
        0.6,
        "FE v1 splits archived at datasets/ml_fe_v1/  |  FE v1 LightGBM archived under models/archive/fe_v1/",
        ha="center",
        fontsize=11,
        color="#444444",
    )
    fig.savefig(OUT / "v12_regen_pipeline.png")
    plt.close(fig)


def fig_champion_selection():
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    models = ["XGBoost", "LightGBM", "Logistic\nRegression"]
    f1 = [0.9171, 0.9168, 0.8966]
    colors = [OK, "#558B2F", "#90A4AE"]
    bars = ax.bar(models, f1, color=colors, edgecolor=TEAL, linewidth=1.5, width=0.55)
    ax.set_ylim(0.88, 0.93)
    ax.set_ylabel("Validation F1")
    ax.set_title(
        "Notebook 07 Champion Selection on FE v2 (Validation F1)",
        fontweight="bold",
        pad=12,
    )
    ax.axhline(0.9171, color="#C62828", linestyle="--", linewidth=1.4, label="Champion threshold (XGB)")
    for bar, val in zip(bars, f1):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0012,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
        )
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(axis="y", alpha=0.35)
    ax.text(
        0.5,
        0.885,
        "Selection protocol: validation F1 → PR-AUC → training time → deployment preference",
        ha="center",
        fontsize=11,
        transform=ax.get_xaxis_transform(),
    )
    fig.savefig(OUT / "v12_champion_selection.png")
    plt.close(fig)


def fig_test_metrics():
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    # FE v1 LightGBM NB08 was near-perfect (ceiling ~1.0); FE v2 XGB is honest
    fe_v1 = [1.000, 1.000, 1.000, 1.000, 1.000, 1.000]
    fe_v2 = [0.9912, 0.9771, 0.8763, 0.9239, 0.9912, 0.9614]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, fe_v1, w, label="FE v1 LightGBM (archived ceiling)", color="#90A4AE", edgecolor=TEAL)
    b2 = ax.bar(x + w / 2, fe_v2, w, label="FE v2 XGBoost (official)", color="#2E7D32", edgecolor=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0.80, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Notebook 08 Test Metrics — FE v1 Ceiling vs FE v2 Honest Champion", fontweight="bold", pad=12)
    ax.legend(fontsize=11, loc="lower left")
    ax.grid(axis="y", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
    fig.savefig(OUT / "v12_test_metrics_fe_v1_vs_v2.png")
    plt.close(fig)


def fig_phiusiil():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.5))

    ax = axes[0]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    vals = [0.811, 0.992, 0.564, 0.719, 0.820]
    colors = ["#1565C0", "#2E7D32", "#EF6C00", "#6A1B9A", "#00838F"]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor=TEAL, height=0.65)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Score")
    ax.set_title("PhiUSIIL External Score\n(FE v2 + XGBoost + polarity remap)", fontweight="bold")
    for bar, val in zip(bars, vals[::-1]):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.35)

    ax = axes[1]
    cm = np.array([[134371, 479], [44047, 56898]])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Legit (0)", "Pred Phish (1)"], fontsize=11)
    ax.set_yticklabels(["True Legit (0)", "True Phish (1)"], fontsize=11)
    ax.set_title("Confusion Matrix (project polarity)", fontweight="bold")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=14, fontweight="bold", color="#111111")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("External Validity after FE v2 Migration", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "v12_phiusiil_fe_v2.png")
    plt.close(fig)


def fig_deployment():
    fig, ax = plt.subplots(figsize=(14.0, 7.5))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title(
        "Adaptive Deployment Bootstrap v1.0 — Artefact Layout",
        fontweight="bold",
        pad=14,
    )

    _box(ax, 0.4, 5.2, 4.0, 1.8, "Source Champion\nmodels/tuned/XGBoost/\nmodel_bundle.joblib\n(FE v2 ModelBundle)", fc=BLUE, fontsize=11, weight="bold")
    _arrow(ax, 4.4, 6.1, 5.4, 6.1)
    _box(ax, 5.4, 4.6, 8.1, 2.6, "models/deployed/\n• champion.joblib  (full ModelBundle copy)\n• current_model.joblib  (XGBClassifier for VersionManager)\n• metadata.json  (v1.0 + DeploymentMetadata fields)\n• baseline_distribution.csv / baseline_v1.0.csv  (train features)", fc=GREEN, fontsize=11, weight="bold")

    _box(ax, 0.4, 2.2, 6.2, 1.8, "PSI baseline\n850,868 × 18 from datasets/ml/train.csv\n(no retrain)", fc=ORANGE, fontsize=12, weight="bold")
    _box(ax, 7.2, 2.2, 6.3, 1.8, "models/archive/\nexists (FE v1 preserved)\nVersionManager ready", fc=PURPLE, fontsize=12, weight="bold")

    _box(
        ax,
        1.5,
        0.35,
        11.0,
        1.4,
        "Bootstrap script: scripts/bootstrap_adaptive_v1.py  |  No notebooks / adaptive logic modified",
        fc=WARN,
        fontsize=12,
        weight="bold",
    )
    fig.savefig(OUT / "v12_deployment_bootstrap.png")
    plt.close(fig)


def fig_adaptive_cycle():
    fig, ax = plt.subplots(figsize=(15.0, 8.2))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(
        "Adaptive Cycle (Audited) — Conjunctive Drift Gate Before Retrain",
        fontweight="bold",
        pad=14,
    )

    flow = [
        (0.3, 5.8, "1. Log\nprediction", LIGHT),
        (2.7, 5.8, "2. Verify\nlabel", LIGHT),
        (5.1, 5.8, "3. Adaptive\ndataset +", LIGHT),
        (7.5, 5.8, "4. Sliding\nwindow\n(500)", BLUE),
        (9.9, 5.8, "5. Evaluate\ncycle\n(if full)", ORANGE),
    ]
    for x, y, text, fc in flow:
        _box(ax, x, y, 2.1, 1.8, text, fc=fc, fontsize=11, weight="bold")
    for i in range(len(flow) - 1):
        _arrow(ax, flow[i][0] + 2.1, 6.7, flow[i + 1][0], 6.7)

    _box(ax, 1.0, 3.2, 3.0, 1.6, "PSI trigger\nany feature ≥ 0.25", fc=RED, fontsize=11, weight="bold")
    _box(ax, 4.5, 3.2, 3.0, 1.6, "KS trigger\nany p < 0.05", fc=RED, fontsize=11, weight="bold")
    _box(ax, 8.0, 3.2, 3.0, 1.6, "Perf trigger\nΔF1 ≥ 0.05", fc=RED, fontsize=11, weight="bold")
    _box(ax, 11.5, 3.2, 3.0, 1.6, "Retrain only if\nPSI ∧ KS ∧ Perf", fc=WARN, fontsize=11, weight="bold")
    _arrow(ax, 2.5, 4.8, 2.5, 4.8)
    ax.text(7.5, 5.15, "DriftDetector", ha="center", fontsize=12, fontweight="bold", color=TEAL)

    _box(ax, 1.5, 0.6, 5.0, 1.8, "Train candidate:\noriginal train ∪ ALL adaptive\n(default LightGBM — gap)", fc=ORANGE, fontsize=11, weight="bold")
    _box(ax, 7.2, 0.6, 6.3, 1.8, "Promote if candidate F1 > current F1\nVersionManager → current_model.joblib", fc=GREEN, fontsize=11, weight="bold")
    fig.savefig(OUT / "v12_adaptive_cycle_audit.png")
    plt.close(fig)


def fig_gaps():
    fig, ax = plt.subplots(figsize=(14.5, 8.0))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 8.0)
    ax.axis("off")
    ax.set_title(
        "Pre–Notebook 09 Gaps Identified by Adaptive Framework Audit",
        fontweight="bold",
        pad=14,
    )

    gaps = [
        (0.4, 5.8, "FE v2 contract\ndeclared but not\nenforced at runtime", ORANGE),
        (3.9, 5.8, "Retrain default =\nLightGBM, not\nXGBoost champion", RED),
        (7.4, 5.8, "MIN_VERIFIED=200\nCONFIDENCE=0.90\nunused gates", ORANGE),
        (10.9, 5.8, "No stream loop;\ncycle is manually\ninvoked", WARN),
        (0.4, 3.2, "Window (500) for\ndrift; retrain uses\nfull adaptive history", BLUE),
        (3.9, 3.2, "In-memory logger\n& adaptive dataset\n(no persistence)", PURPLE),
        (7.4, 3.2, "champion.joblib\nnot updated on\npromote", ORANGE),
        (10.9, 3.2, "No progressive /\nsoft drift modes\n(AND only)", WARN),
    ]
    for x, y, text, fc in gaps:
        _box(ax, x, y, 3.2, 2.0, text, fc=fc, fontsize=11, weight="bold")

    _box(
        ax,
        1.5,
        0.6,
        11.5,
        1.8,
        "NB09 must decide: trainer family, gate wiring, stream simulation cadence,\nand whether window-only vs full-history training is the research protocol.",
        fc=GREEN,
        fontsize=12,
        weight="bold",
    )
    fig.savefig(OUT / "v12_nb09_gaps.png")
    plt.close(fig)


def main() -> None:
    fig_progress()
    fig_fe_architecture()
    fig_regen_pipeline()
    fig_champion_selection()
    fig_test_metrics()
    fig_phiusiil()
    fig_deployment()
    fig_adaptive_cycle()
    fig_gaps()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
