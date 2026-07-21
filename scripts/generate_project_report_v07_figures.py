"""Generate clear, readable milestone diagrams for Project Report v07."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v07"
METRICS = ROOT / "reports" / "baselines" / "metrics.csv"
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
        "Research Progress Timeline — Milestone v07 Focus",
        fontweight="bold",
        color=TEAL,
        pad=14,
    )

    stages = [
        (0.25, "01–05\nData + FE\n+ Splits", LIGHT, TEAL),
        (2.55, "v06\nML-Ready\nFreeze", LIGHT, TEAL),
        (4.85, "src/ml\nPackage\nv1.0.0", "#D8F3DC", OK),
        (7.15, "NB06\nBaseline\nComparison", "#D8F3DC", OK),
        (9.45, "Next\nNB07\nTuning", WARN, GOLD),
        (11.75, "Later\nNB08–09\nEval / Adapt", LIGHT, TEAL),
    ]
    for x, text, fc, ec in stages:
        _box(ax, x, 2.4, 2.0, 2.3, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    for i in range(len(stages) - 1):
        x1 = stages[i][0] + 2.0
        x2 = stages[i + 1][0]
        _arrow(ax, x1 + 0.05, 3.55, x2 - 0.05, 3.55)

    _box(
        ax,
        0.6,
        0.45,
        13.2,
        1.4,
        "v07 milestone: reusable ML package + validation-only baseline ranking of six algorithms\n"
        "(no test selection • no SMOTE • no hyperparameter tuning • no SHAP)",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
    )
    path = OUT / "v07_progress_timeline.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_ml_architecture():
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(
        "src/ml Package Architecture (v1.0.0)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    modules = [
        (0.4, 5.8, "constants.py\nseeds • paths\nfeature contract", LIGHT),
        (3.5, 5.8, "data.py\nload_ml_datasets()\nX excludes url/source", LIGHT),
        (6.6, 5.8, "baselines.py\n6 default models\nscaling flags", LIGHT),
        (9.7, 5.8, "metrics.py\nF1 • ROC-AUC\nPR-AUC • CM", LIGHT),
        (0.4, 3.2, "train_eval.py\nrun_baselines()\nvalidation-first", "#D8F3DC"),
        (3.5, 3.2, "visualization.py\nROC • PR • CM\noverlays", LIGHT),
        (6.6, 3.2, "io.py\nsave_baseline_experiment()\nbundles (later)", LIGHT),
        (9.7, 3.2, "Notebook 06\norchestration only\nno business logic", WARN),
    ]
    for x, y, text, fc in modules:
        _box(ax, x, y, 2.8, 1.8, text, fc=fc, ec=TEAL, fontsize=11, weight="bold")

    _box(
        ax,
        0.6,
        0.5,
        12.2,
        2.0,
        "Design contract\n"
        "• Catalog v2 feature names imported from src.feature_engineering.constants\n"
        "• DEVELOPMENT_MODE=False by default • evaluate_splits=('validation',) by default\n"
        "• Scaling applied inside train_eval for Logistic Regression and MLP only",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
    )
    path = OUT / "v07_ml_package_architecture.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_nb06_flow():
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.set_title(
        "Notebook 06 Orchestration Flow (Validation Only)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    steps = [
        (0.35, "Load\ntrain + val\n(test unused)", LIGHT),
        (2.55, "get_baseline\n_models()\n6 estimators", LIGHT),
        (4.75, "run_baselines()\nfit on train\nscore validation", "#D8F3DC"),
        (6.95, "Metrics table\nsort by F1\n(+ PR-AUC, time)", LIGHT),
        (9.15, "ROC / PR / CM\nvia visualization", LIGHT),
        (11.35, "save_baseline\n_experiment()", "#D8F3DC"),
    ]
    for x, text, fc in steps:
        _box(ax, x, 3.6, 1.9, 2.2, text, fc=fc, ec=TEAL, fontsize=10, weight="bold")
    for i in range(len(steps) - 1):
        x1 = steps[i][0] + 1.9
        x2 = steps[i + 1][0]
        _arrow(ax, x1 + 0.04, 4.7, x2 - 0.04, 4.7)

    _box(
        ax,
        0.5,
        0.6,
        12.5,
        2.2,
        "Out of scope in NB06\n"
        "Hyperparameter tuning  •  SHAP  •  Adaptive learning  •  Cross-validation\n"
        "Test-set model selection  •  SMOTE / resampling  •  Feature engineering changes",
        fc=WARN,
        ec=GOLD,
        fontsize=11,
    )
    path = OUT / "v07_notebook06_flow.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def _load_ranked() -> pd.DataFrame:
    df = pd.read_csv(METRICS)
    v = df.loc[df["split"] == "validation"].copy()
    return v.sort_values(
        ["f1", "pr_auc", "training_time"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def fig_f1_ranking():
    v = _load_ranked()
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    y = np.arange(len(v))
    # Show (1 - F1) * 1e4 as "missed F1 points ×10⁴" for readability near ceiling
    shortfall = (1.0 - v["f1"].to_numpy()) * 10_000
    colors = [OK if i == 0 else ACCENT if i < 3 else TEAL for i in range(len(v))]
    bars = ax.barh(y, shortfall, color=colors, edgecolor="white", height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(v["model"].tolist())
    ax.invert_yaxis()
    ax.set_xlabel("F1 shortfall from 1.0  (×10⁴)   —   smaller is better")
    ax.set_title(
        "Validation F1 Ranking — Distance from Perfect Score",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    for bar, f1, model in zip(bars, v["f1"], v["model"]):
        ax.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"F1 = {f1:.6f}",
            va="center",
            fontsize=11,
        )
    ax.set_xlim(0, max(shortfall.max() * 1.35, 1))
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.02,
        "All models are near ceiling; ranking differences are tiny absolute gaps.",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    path = OUT / "v07_validation_f1_ranking.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_training_time():
    v = _load_ranked().sort_values("training_time", ascending=True)
    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    y = np.arange(len(v))
    colors = [OK if t < 5 else GOLD if t < 30 else "#B71C1C" for t in v["training_time"]]
    bars = ax.barh(y, v["training_time"], color=colors, edgecolor="white", height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(v["model"].tolist())
    ax.set_xlabel("Training time (seconds) on full train set (n = 850,868)")
    ax.set_title(
        "Baseline Training Time Comparison (Validation Experiment)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    for bar, t in zip(bars, v["training_time"]):
        ax.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{t:.2f} s",
            va="center",
            fontsize=11,
        )
    ax.set_xlim(0, v["training_time"].max() * 1.25)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    path = OUT / "v07_training_time.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_error_counts():
    v = _load_ranked()
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    x = np.arange(len(v))
    width = 0.38
    fp = v["false_positive"].to_numpy()
    fn = v["false_negative"].to_numpy()
    b1 = ax.bar(x - width / 2, fp, width, label="False Positives", color=ACCENT)
    b2 = ax.bar(x + width / 2, fn, width, label="False Negatives", color=GOLD)
    ax.set_xticks(x)
    ax.set_xticklabels(v["model"].tolist(), rotation=18, ha="right")
    ax.set_ylabel("Error count on validation (n = 106,359)")
    ax.set_title(
        "Validation Confusion Errors by Model (Absolute Counts)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )
    ax.legend(frameon=False, fontsize=11)
    ax.set_ylim(0, max(fp.max(), fn.max()) + 2.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.12,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.02,
        "RF: 0 FP / 1 FN   •   XGBoost & LightGBM: 1 FP / 0 FN   •   LR: 8 FP / 2 FN",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    path = OUT / "v07_error_counts.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_pipeline_status():
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "Pipeline Phase Status After Milestone v07",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    done = [
        (0.4, 5.2, "01 Dataset Study"),
        (3.5, 5.2, "02 Preprocessing"),
        (6.6, 5.2, "03 EDA"),
        (9.7, 5.2, "04 Feature Eng."),
        (0.4, 3.2, "05 Dataset Prep"),
        (3.5, 3.2, "06 Baselines"),
    ]
    for x, y, text in done:
        _box(ax, x, y, 2.8, 1.4, text + "\nDONE", fc="#D8F3DC", ec=OK, fontsize=11, weight="bold")

    pending = [
        (6.6, 3.2, "07 Tuning\nNEXT"),
        (9.7, 3.2, "08 Eval / SHAP"),
        (3.5, 1.0, "09 Adaptive Learning"),
        (6.6, 1.0, "FastAPI + React"),
    ]
    for x, y, text in pending:
        fc = WARN if "NEXT" in text else LIGHT
        ec = GOLD if "NEXT" in text else TEAL
        _box(ax, x, y, 2.8, 1.4, text, fc=fc, ec=ec, fontsize=11, weight="bold")

    path = OUT / "v07_pipeline_status.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_research_decisions():
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title(
        "Research Decisions — Imbalance & Evaluation Protocol",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    decisions = [
        (
            0.4,
            4.6,
            6.0,
            2.4,
            "KEEP: Natural class prior\n"
            "~15.3:1  •  no SMOTE\n"
            "no undersampling at prep/train\n"
            "imbalance-aware metrics (F1, PR-AUC)",
            "#D8F3DC",
            OK,
        ),
        (
            7.0,
            4.6,
            6.0,
            2.4,
            "KEEP: Validation-first protocol\n"
            "NB06 scores validation only\n"
            "test reserved for Notebook 08\n"
            "no test-set model selection",
            "#D8F3DC",
            OK,
        ),
        (
            0.4,
            1.4,
            6.0,
            2.6,
            "DEFER: Class weighting / SMOTE\n"
            "Not required for remediation:\n"
            "phishing recall already ≈ 1.0\n"
            "Optional ablation later only",
            WARN,
            GOLD,
        ),
        (
            7.0,
            1.4,
            6.0,
            2.6,
            "INTERPRET WITH CAUTION\n"
            "Near-ceiling scores expected under\n"
            "source–label coupling\n"
            "(Tranco↔legit, PhishTank↔phish)",
            "#FCE4EC",
            "#C62828",
        ),
    ]
    for x, y, w, h, text, fc, ec in decisions:
        _box(ax, x, y, w, h, text, fc=fc, ec=ec, fontsize=11, weight="bold")

    path = OUT / "v07_research_decisions.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def fig_source_label_coupling():
    """Dedicated figure: source–label coupling as a first-class validity threat."""
    fig, ax = plt.subplots(figsize=(14.0, 8.2))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(
        "Critical Limitation — Source–Label Coupling (Must Be Documented)",
        fontweight="bold",
        color="#C62828",
        pad=14,
    )

    _box(
        ax,
        0.4,
        5.6,
        4.0,
        2.0,
        "DATA SOURCE\nTranco top domains\n(benign prior list)",
        fc="#E3F2FD",
        ec=BLUE,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        5.0,
        5.6,
        4.0,
        2.0,
        "FORCED MAPPING\nsource ≡ label\nin master construction",
        fc="#FFF3CD",
        ec=GOLD,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        9.6,
        5.6,
        4.0,
        2.0,
        "LABEL\nlabel = 0\n(legitimate)",
        fc="#E8F5E9",
        ec=OK,
        fontsize=12,
        weight="bold",
    )
    _arrow(ax, 4.4, 6.6, 5.0, 6.6)
    _arrow(ax, 9.0, 6.6, 9.6, 6.6)

    _box(
        ax,
        0.4,
        3.2,
        4.0,
        2.0,
        "DATA SOURCE\nPhishTank verified\nphishing URLs",
        fc="#FCE4EC",
        ec="#C62828",
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        5.0,
        3.2,
        4.0,
        2.0,
        "FORCED MAPPING\nsource ≡ label\nin master construction",
        fc="#FFF3CD",
        ec=GOLD,
        fontsize=12,
        weight="bold",
    )
    _box(
        ax,
        9.6,
        3.2,
        4.0,
        2.0,
        "LABEL\nlabel = 1\n(phishing)",
        fc="#FFEBEE",
        ec="#C62828",
        fontsize=12,
        weight="bold",
    )
    _arrow(ax, 4.4, 4.2, 5.0, 4.2)
    _arrow(ax, 9.0, 4.2, 9.6, 4.2)

    _box(
        ax,
        0.5,
        0.35,
        13.0,
        2.4,
        "WHY THIS MATTERS FOR NOTEBOOK 06 / DISSERTATION\n"
        "• Models never receive `source` as an input — but lexical/domain/keyword features can still\n"
        "  separate corpus styles that co-occur with source (and therefore with label).\n"
        "• Near-perfect F1 / ROC-AUC / PR-AUC can therefore overstate real-world phishing difficulty.\n"
        "• Correct claim: strong separability under this frozen Catalog v2 + corpus construction.\n"
        "• Incorrect claim: proven general phishing detector for open-web traffic.\n"
        "• Carry forward: disclose in NB07–NB08; do not hide behind imbalance or tuning narratives.",
        fc="#FFEBEE",
        ec="#C62828",
        fontsize=11,
        weight="bold",
    )

    path = OUT / "v07_source_label_coupling.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    fig_progress_timeline()
    fig_ml_architecture()
    fig_nb06_flow()
    fig_f1_ranking()
    fig_training_time()
    fig_error_counts()
    fig_pipeline_status()
    fig_research_decisions()
    fig_source_label_coupling()
    print(f"All figures written under {OUT}")


if __name__ == "__main__":
    main()
