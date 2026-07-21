"""Generate clear, readable milestone diagrams for Project Report v08."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v08"
TUNING = ROOT / "reports" / "tuning"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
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
BLUE = "#1F4E79"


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


def fig_progress_timeline():
    fig, ax = plt.subplots(figsize=(14.5, 6.5))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title(
        "Research Progress Timeline — Milestone v08 Focus",
        fontweight="bold",
        color=TEAL,
        pad=14,
    )
    stages = [
        (0.25, "01–05\nData + FE\n+ Splits", LIGHT, TEAL),
        (2.55, "v07\nNB06\nBaselines", LIGHT, TEAL),
        (4.85, "src/ml\ntuning.py", "#D8F3DC", OK),
        (7.15, "NB07\nHyperparam\nTuning", "#D8F3DC", OK),
        (9.45, "Champion\nLightGBM\nbundle", "#D8F3DC", OK),
        (11.75, "Next\nNB08\nTest + SHAP", WARN, GOLD),
    ]
    for x, text, fc, ec in stages:
        _box(ax, x, 2.4, 2.0, 2.3, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    for i in range(len(stages) - 1):
        _arrow(ax, stages[i][0] + 2.05, 3.55, stages[i + 1][0] - 0.05, 3.55)
    _box(
        ax,
        0.6,
        0.4,
        13.2,
        1.5,
        "v08 milestone: reproducible RandomizedSearchCV protocol + champion selection\n"
        "(validation only • no test • no SMOTE • limited metric gains expected under ceiling)",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
    )
    path = OUT / "v08_progress_timeline.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_model_selection_rationale():
    fig, ax = plt.subplots(figsize=(14.0, 8.5))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    ax.set_title(
        "Why Models Were Tuned vs Excluded (Notebook 07)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    _box(
        ax,
        0.4,
        5.6,
        4.2,
        2.4,
        "TUNED: XGBoost\n"
        "Primary NB06 candidate\n"
        "Fast, strong defaults\n"
        "Deployment-ready family",
        fc="#D8F3DC",
        ec=OK,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        4.9,
        5.6,
        4.2,
        2.4,
        "TUNED: LightGBM\n"
        "Tied/near-tied with XGB\n"
        "Fast histogram boosting\n"
        "Primary alternate family",
        fc="#D8F3DC",
        ec=OK,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        9.4,
        5.6,
        4.2,
        2.4,
        "TUNED: Logistic Regression\n"
        "Interpretable linear ref.\n"
        "Scaled features only\n"
        "Explainability baseline",
        fc="#D8F3DC",
        ec=OK,
        fontsize=12,
        weight="bold",
    )

    _box(
        ax,
        0.4,
        2.8,
        4.2,
        2.3,
        "NOT TUNED: Random Forest\n"
        "Near-tied F1 in NB06\n"
        "Much slower (~27 s)\n"
        "Low marginal research value",
        fc="#FFEBEE",
        ec=RED,
        fontsize=11,
        weight="bold",
    )
    _box(
        ax,
        4.9,
        2.8,
        4.2,
        2.3,
        "NOT TUNED: Decision Tree\n"
        "Weaker than ensembles\n"
        "Already covered by RF/boost\n"
        "Avoid redundant search cost",
        fc="#FFEBEE",
        ec=RED,
        fontsize=11,
        weight="bold",
    )
    _box(
        ax,
        9.4,
        2.8,
        4.2,
        2.3,
        "NOT TUNED: MLP\n"
        "Slowest baseline (~32 s)\n"
        "Harder to tune fairly\n"
        "Not needed under ceiling",
        fc="#FFEBEE",
        ec=RED,
        fontsize=11,
        weight="bold",
    )

    _box(
        ax,
        0.5,
        0.35,
        13.0,
        2.0,
        "Selection principle: tune families with the best NB06 evidence-to-cost ratio.\n"
        "Do not expand search to every algorithm when defaults already saturate validation metrics.",
        fc=WARN,
        ec=GOLD,
        fontsize=12,
        weight="bold",
    )
    path = OUT / "v08_model_selection_rationale.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_tuning_flow():
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.set_title(
        "Notebook 07 Tuning Protocol (Train Search → Validation Once)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    steps = [
        (0.3, "Load frozen\ntrain + val\n(test unused)", LIGHT),
        (2.5, "Search spaces\nXGB / LGBM / LR\nn_iter=25", LIGHT),
        (4.7, "RandomizedSearchCV\ncv=3, scoring=f1\non TRAIN only", "#D8F3DC"),
        (6.9, "Refit best params\nrun_model()\nvalidation once", "#D8F3DC"),
        (9.1, "Compare to\nfrozen NB06\nbaselines", LIGHT),
        (11.3, "Select champion\n+ ModelBundle", "#D8F3DC"),
    ]
    for x, text, fc in steps:
        _box(ax, x, 3.5, 1.95, 2.3, text, fc=fc, ec=TEAL, fontsize=10, weight="bold")
    for i in range(len(steps) - 1):
        _arrow(ax, steps[i][0] + 1.95, 4.65, steps[i + 1][0] - 0.02, 4.65)
    _box(
        ax,
        0.5,
        0.5,
        12.5,
        2.3,
        "Goal is NOT vanity metric inflation beyond 0.9999\n"
        "Goal IS a reproducible, efficient selection protocol under near-ceiling baselines\n"
        "LR search uses StandardScaler+Pipeline inside CV; final eval still via train_eval scaling contract",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
    )
    path = OUT / "v08_tuning_protocol_flow.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_baseline_vs_tuned():
    cmp = pd.read_csv(TUNING / "baseline_vs_tuned.csv")
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    x = np.arange(len(cmp))
    width = 0.36
    # Show F1 shortfall from 1.0 × 10^4 for readability
    base_short = (1.0 - cmp["baseline_f1"].to_numpy()) * 10_000
    tuned_short = (1.0 - cmp["tuned_f1"].to_numpy()) * 10_000
    b1 = ax.bar(x - width / 2, base_short, width, label="Baseline F1 shortfall ×10⁴", color=ACCENT)
    b2 = ax.bar(x + width / 2, tuned_short, width, label="Tuned F1 shortfall ×10⁴", color=OK)
    ax.set_xticks(x)
    ax.set_xticklabels(cmp["model"].tolist(), rotation=12, ha="right")
    ax.set_ylabel("F1 shortfall from 1.0  (×10⁴)  — smaller is better")
    ax.set_title(
        "Baseline vs Tuned Validation F1 (Distance from Perfect)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    ax.legend(frameon=False, fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bars, vals in ((b1, cmp["baseline_f1"]), (b2, cmp["tuned_f1"])):
        for bar, f1 in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{f1:.6f}",
                ha="center",
                va="bottom",
                fontsize=9,
                rotation=0,
            )
    fig.text(
        0.5,
        0.02,
        "Improvements are tiny (expected). LightGBM reaches F1 = 1.000000 on validation.",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    path = OUT / "v08_baseline_vs_tuned_f1.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_search_runtime():
    m = pd.read_csv(TUNING / "metrics.csv")
    m = m.sort_values("search_time", ascending=True)
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    y = np.arange(len(m))
    colors = [OK if t < 60 else GOLD if t < 180 else RED for t in m["search_time"]]
    bars = ax.barh(y, m["search_time"], color=colors, edgecolor="white", height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(m["model"].tolist())
    ax.set_xlabel("RandomizedSearchCV wall time (seconds)  |  n_iter=25, cv=3")
    ax.set_title(
        "Hyperparameter Search Runtime by Model",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    for bar, t in zip(bars, m["search_time"]):
        ax.text(
            bar.get_width() + 2,
            bar.get_y() + bar.get_height() / 2,
            f"{t:.1f} s",
            va="center",
            fontsize=11,
        )
    ax.set_xlim(0, m["search_time"].max() * 1.2)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    path = OUT / "v08_search_runtime.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_selection_protocol():
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "Champion Selection Protocol → LightGBM",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    ranks = [
        (0.5, 5.2, "1. Validation F1\n(descending)", "#D8F3DC", OK),
        (3.6, 5.2, "2. Validation PR-AUC\n(descending)", "#D8F3DC", OK),
        (6.7, 5.2, "3. Training time\n(ascending)", LIGHT, TEAL),
        (9.8, 5.2, "4. Deployment pref.\nXGB > LGBM > LR", LIGHT, TEAL),
    ]
    for x, y, text, fc, ec in ranks:
        _box(ax, x, y, 2.8, 1.5, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    for i in range(len(ranks) - 1):
        _arrow(ax, ranks[i][0] + 2.8, 5.95, ranks[i + 1][0] - 0.05, 5.95)

    _box(
        ax,
        1.5,
        2.6,
        10.5,
        2.0,
        "CHAMPION: LightGBM\n"
        "Validation F1 = 1.000000  •  PR-AUC = 1.000000  •  refit train ≈ 2.29 s\n"
        "Bundle: models/tuned/LightGBM/model_bundle.joblib",
        fc="#D8F3DC",
        ec=OK,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        0.6,
        0.4,
        12.3,
        1.7,
        "Justification: highest validation F1 among tuned candidates.\n"
        "XGBoost remained extremely close; LR improved modestly but stayed below boosters.",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
    )
    path = OUT / "v08_champion_selection.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_limitations():
    fig, ax = plt.subplots(figsize=(14.0, 8.5))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    ax.set_title(
        "Standing Limitations & Problems Documented in Milestone v08",
        fontweight="bold",
        color=RED,
        pad=12,
    )
    items = [
        (
            0.4,
            5.5,
            6.4,
            2.5,
            "SOURCE–LABEL COUPLING\n"
            "Tranco ↔ legitimate\n"
            "PhishTank ↔ phishing\n"
            "Near-perfect scores ≠ open-web proof",
            "#FFEBEE",
            RED,
        ),
        (
            7.2,
            5.5,
            6.4,
            2.5,
            "METRIC CEILING\n"
            "NB06 defaults already ≈ 0.999+\n"
            "Tuning gains are tiny\n"
            "Do not claim SOTA breakthroughs",
            "#FFF3CD",
            GOLD,
        ),
        (
            0.4,
            2.6,
            6.4,
            2.5,
            "CONSTRUCT VALIDITY\n"
            "Lexical features may separate\n"
            "corpus style, not phishing intent\n"
            "`source` excluded from X, but styles remain",
            "#FFEBEE",
            RED,
        ),
        (
            7.2,
            2.6,
            6.4,
            2.5,
            "ENGINEERING FRICTION\n"
            "Import path typo (fixed)\n"
            "joblib cleanup noise on Windows\n"
            "Full-train search is expensive",
            WARN,
            GOLD,
        ),
    ]
    for x, y, w, h, text, fc, ec in items:
        _box(ax, x, y, w, h, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    _box(
        ax,
        0.5,
        0.35,
        13.0,
        1.8,
        "Carry-forward: restate coupling + ceiling in NB08 test evaluation and dissertation limitations.\n"
        "Adaptive learning later addresses distribution shift — not solved by tuning alone.",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
        weight="bold",
    )
    path = OUT / "v08_limitations_and_problems.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_pipeline_status():
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.set_title(
        "Pipeline Phase Status After Milestone v08",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    done = [
        (0.4, 4.8, "01–05\nData pipeline"),
        (3.5, 4.8, "06 Baselines"),
        (6.6, 4.8, "07 Tuning"),
        (9.7, 4.8, "Champion\nLightGBM"),
    ]
    for x, y, text in done:
        _box(ax, x, y, 2.8, 1.6, text + "\nDONE", fc="#D8F3DC", ec=OK, fontsize=11, weight="bold")
    pending = [
        (3.5, 2.0, "08 Test + SHAP\nNEXT"),
        (6.6, 2.0, "09 Adaptive\nLearning"),
        (9.7, 2.0, "FastAPI +\nReact"),
    ]
    for x, y, text in pending:
        fc = WARN if "NEXT" in text else LIGHT
        ec = GOLD if "NEXT" in text else TEAL
        _box(ax, x, y, 2.8, 1.6, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    path = OUT / "v08_pipeline_status.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_source_coupling_reminder():
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title(
        "Reminder — Source–Label Coupling Still Applies After Tuning",
        fontweight="bold",
        color=RED,
        pad=12,
    )
    _box(ax, 0.5, 3.8, 3.8, 2.0, "Tranco\n→ label = 0", fc="#E3F2FD", ec=BLUE, fontsize=13, weight="bold")
    _box(ax, 4.85, 3.8, 3.8, 2.0, "Forced mapping\nsource ≡ label", fc=WARN, ec=GOLD, fontsize=13, weight="bold")
    _box(ax, 9.2, 3.8, 3.8, 2.0, "PhishTank\n→ label = 1", fc="#FFEBEE", ec=RED, fontsize=13, weight="bold")
    _arrow(ax, 4.3, 4.8, 4.85, 4.8)
    _arrow(ax, 8.65, 4.8, 9.2, 4.8)
    _box(
        ax,
        0.6,
        0.5,
        12.3,
        2.7,
        "Tuned LightGBM F1 = 1.0000 on validation does NOT remove this bias.\n"
        "Correct claim: strong separability under Catalog v2 + this corpus construction.\n"
        "Incorrect claim: proven general phishing detector for open-web traffic.\n"
        "NB08 must disclose this again with the frozen test evaluation.",
        fc="#FFEBEE",
        ec=RED,
        fontsize=12,
        weight="bold",
    )
    path = OUT / "v08_source_label_coupling.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    fig_progress_timeline()
    fig_model_selection_rationale()
    fig_tuning_flow()
    fig_baseline_vs_tuned()
    fig_search_runtime()
    fig_selection_protocol()
    fig_limitations()
    fig_pipeline_status()
    fig_source_coupling_reminder()
    print(f"All figures written under {OUT}")


if __name__ == "__main__":
    main()
