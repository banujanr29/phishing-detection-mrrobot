"""Generate clear, readable milestone diagrams for Project Report v06."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report-figures" / "v06"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.40,
    }
)

TEAL = "#2F4F4F"
OK = "#2E7D32"
LIGHT = "#E8F1F1"
ACCENT = "#1B6B6B"
GOLD = "#C4A35A"
SOFT = "#F7FBFA"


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
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title(
        "Research Progress Timeline — Milestone v06 Focus",
        fontweight="bold",
        color=TEAL,
        pad=14,
    )

    stages = [
        (0.4, "01–03\nMaster\nDataset", LIGHT, TEAL),
        (2.7, "v04\nCatalog v2\n+ FE Design", LIGHT, TEAL),
        (5.0, "v05\nFE Package\nFrozen", LIGHT, TEAL),
        (7.3, "NB04\nFeature\nMatrix v1", "#D8F3DC", OK),
        (9.6, "NB05\nML Splits\n+ Demo", "#D8F3DC", OK),
        (11.9, "Next\nNB06\nBaselines", "#FFF3CD", GOLD),
    ]
    for x, text, fc, ec in stages:
        _box(ax, x, 2.6, 1.9, 2.2, text, fc=fc, ec=ec, fontsize=11, weight="bold")
    for i in range(len(stages) - 1):
        x1 = stages[i][0] + 1.9
        x2 = stages[i + 1][0]
        _arrow(ax, x1 + 0.05, 3.7, x2 - 0.05, 3.7)

    _box(
        ax,
        0.5,
        0.5,
        12.5,
        1.5,
        "v06 documents: production feature matrix export (1,064,586 × 21) "
        "+ stratified ML dataset preparation\n"
        "(train 850,868 / val 106,359 / test 106,359 / demo 1,000) — "
        "no model training in this milestone",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
    )
    fig.savefig(OUT / "v06_progress_timeline.png")
    plt.close(fig)


def fig_notebook04_flow():
    fig, ax = plt.subplots(figsize=(12.8, 8.2))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(
        "Notebook 04 — Feature Engineering Orchestration (Production)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    steps = [
        (4.4, 7.0, "Load master CSV\nurl_dataset_processed.csv\n1,064,586 rows"),
        (4.4, 5.5, "build_feature_matrix()\n18 Approved features\n(package frozen)"),
        (4.4, 4.0, "validate schema + values\nin-memory (fail-fast)"),
        (4.4, 2.5, "Export url_features_v1.csv\n21 columns · 126.7 MB"),
        (4.4, 1.0, "Reports:\nvalidation / statistics /\nextraction_summary"),
    ]
    for x, y, text in steps:
        _box(ax, x, y, 4.0, 1.15, text, fontsize=11)
    for i in range(len(steps) - 1):
        _arrow(ax, 6.4, steps[i][1], 6.4, steps[i + 1][1] + 1.15)

    _box(
        ax,
        0.4,
        2.2,
        3.4,
        3.6,
        "Constraints\n\n• No FE logic in notebook\n"
        "• No feature regeneration\n  after freeze\n"
        "• Dev mode: sample export\n"
        "• Prod mode: full matrix\n"
        "• Validation before CSV",
        fc="#FFF8E7",
        ec=GOLD,
        fontsize=10,
    )
    _box(
        ax,
        9.0,
        2.2,
        3.4,
        3.6,
        "Production result\n\nRows: 1,064,586\n"
        "Columns: 21\n"
        "Features: 18\n"
        "Nulls: 0\n"
        "Schema: PASS\n"
        "Values: PASS\n"
        "Extract ≈ 32.7 s\n"
        "Validate ≈ 27.3 s",
        fc="#E8F5E9",
        ec=OK,
        fontsize=10,
    )
    fig.savefig(OUT / "v06_notebook04_flow.png")
    plt.close(fig)


def fig_notebook05_split():
    fig, ax = plt.subplots(figsize=(13.0, 8.0))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 8.0)
    ax.axis("off")
    ax.set_title(
        "Notebook 05 — Stratified Dataset Preparation (random_state = 42)",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    _box(ax, 4.0, 6.6, 5.0, 1.0, "url_features_v1.csv  ·  1,064,586 rows", fontsize=12, weight="bold")
    _arrow(ax, 6.5, 6.6, 6.5, 5.9)
    _box(
        ax,
        3.2,
        4.7,
        6.6,
        1.2,
        "Boolean → 0/1  ·  Stratified demo hold-out (n = 1,000)\n"
        "Remaining = 1,063,586 → Train 80% / Val 10% / Test 10%",
        fontsize=11,
    )

    outs = [
        (0.4, 2.4, "demo_stream\n1,000\n939 / 61\n(~6.1% phish)", "#E3F2FD"),
        (3.5, 2.4, "train\n850,868\n798,749 / 52,119\n(~6.13% phish)", "#E8F5E9"),
        (6.6, 2.4, "validation\n106,359\n99,844 / 6,515\n(~6.13% phish)", "#FFF3E0"),
        (9.7, 2.4, "test\n106,359\n99,844 / 6,515\n(~6.13% phish)", "#FCE4EC"),
    ]
    for x, y, text, fc in outs:
        _box(ax, x, y, 2.8, 2.0, text, fc=fc, fontsize=10, weight="bold")

    _arrow(ax, 4.2, 4.7, 1.8, 4.4)
    _arrow(ax, 5.5, 4.7, 4.9, 4.4)
    _arrow(ax, 7.5, 4.7, 8.0, 4.4)
    _arrow(ax, 8.8, 4.7, 11.1, 4.4)

    _box(
        ax,
        0.5,
        0.35,
        12.0,
        1.5,
        "Mutual URL exclusivity verified across train / validation / test / demo_stream\n"
        "Metadata url + source retained for traceability & demo APIs — NEVER used as model inputs\n"
        "No scaling · No SMOTE · No feature selection · No model training in Notebook 05",
        fc=SOFT,
        ec=ACCENT,
        fontsize=11,
    )
    fig.savefig(OUT / "v06_notebook05_split_flow.png")
    plt.close(fig)


def fig_split_sizes():
    labels = ["Train", "Validation", "Test", "Demo stream"]
    sizes = [850868, 106359, 106359, 1000]
    colors = ["#2E7D32", "#EF6C00", "#C2185B", "#1565C0"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    fig.suptitle(
        "ML Dataset Sizes after Notebook 05 (counts are exact)",
        fontweight="bold",
        color=TEAL,
        fontsize=15,
    )

    ax0 = axes[0]
    bars = ax0.bar(labels, sizes, color=colors, edgecolor=TEAL, linewidth=1.2, width=0.65)
    ax0.set_ylabel("Number of rows")
    ax0.set_ylim(0, 980000)
    ax0.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, sizes):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 18000,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax0.set_title("Absolute row counts", fontweight="bold")

    ax1 = axes[1]
    # Pie of train/val/test only (demo is tiny) — show remaining after demo
    rem_labels = ["Train 80%", "Validation 10%", "Test 10%"]
    rem_sizes = [850868, 106359, 106359]
    wedges, texts, autotexts = ax1.pie(
        rem_sizes,
        labels=rem_labels,
        colors=["#2E7D32", "#EF6C00", "#C2185B"],
        autopct=lambda p: f"{p:.1f}%",
        startangle=90,
        textprops={"fontsize": 11},
        pctdistance=0.65,
    )
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_fontsize(12)
    ax1.set_title("Train / Val / Test share of remaining rows", fontweight="bold")

    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(OUT / "v06_split_sizes.png")
    plt.close(fig)


def fig_class_balance():
    sets = ["Original", "Train", "Validation", "Test", "Demo"]
    legit = [999376, 798749, 99844, 99844, 939]
    phish = [65210, 52119, 6515, 6515, 61]
    pct = [100 * p / (l + p) for l, p in zip(legit, phish)]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    fig.suptitle(
        "Class Balance Preservation (Stratified Splits, random_state=42)",
        fontweight="bold",
        color=TEAL,
        fontsize=15,
    )

    ax0 = axes[0]
    x = np.arange(len(sets))
    w = 0.38
    b0 = ax0.bar(x - w / 2, legit, width=w, label="Legitimate (0)", color="#4CAF50", edgecolor=TEAL)
    b1 = ax0.bar(x + w / 2, phish, width=w, label="Phishing (1)", color="#E53935", edgecolor=TEAL)
    ax0.set_xticks(x)
    ax0.set_xticklabels(sets)
    ax0.set_yscale("log")
    ax0.set_ylabel("Row count (log scale)")
    ax0.legend(loc="upper right", fontsize=10)
    ax0.grid(axis="y", alpha=0.25)
    ax0.set_title("Absolute class counts", fontweight="bold")
    # annotate phishing counts only (legible)
    for bar, val in zip(b1, phish):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=0,
        )

    ax1 = axes[1]
    bars = ax1.bar(sets, pct, color="#00897B", edgecolor=TEAL, width=0.55)
    ax1.axhline(6.125, color="#B71C1C", linestyle="--", linewidth=1.8, label="Original ≈ 6.125%")
    ax1.set_ylim(0, 10)
    ax1.set_ylabel("Phishing percentage (%)")
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_title("Phishing rate by dataset", fontweight="bold")
    for bar, val in zip(bars, pct):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.25,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(OUT / "v06_class_balance.png")
    plt.close(fig)


def fig_pipeline_status():
    fig, ax = plt.subplots(figsize=(12.5, 7.5))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.set_title(
        "URL Research Pipeline Status after Milestone v06",
        fontweight="bold",
        color=TEAL,
        pad=12,
    )

    rows = [
        (6.2, "01 Dataset Study", "DONE", OK),
        (5.3, "02 Cleaning & Processing", "DONE", OK),
        (4.4, "03 Master Dataset Construction", "DONE", OK),
        (3.5, "04 Feature Engineering (matrix export)", "DONE / FROZEN", OK),
        (2.6, "05 Dataset Preparation & Splitting", "DONE / FROZEN", OK),
        (1.7, "06 Baseline Model Comparison", "NEXT", GOLD),
        (0.8, "07–09 Tuning · Eval/Explain · Adaptive", "PLANNED", TEAL),
    ]
    for y, name, status, ec in rows:
        fc = "#E8F5E9" if status.startswith("DONE") else ("#FFF8E1" if status == "NEXT" else LIGHT)
        _box(ax, 1.0, y, 7.5, 0.75, name, fc=fc, ec=ec, fontsize=12, weight="bold")
        _box(ax, 8.8, y, 2.8, 0.75, status, fc=fc, ec=ec, fontsize=11, weight="bold")

    fig.savefig(OUT / "v06_pipeline_status.png")
    plt.close(fig)


def main() -> None:
    fig_progress_timeline()
    fig_notebook04_flow()
    fig_notebook05_split()
    fig_split_sizes()
    fig_class_balance()
    fig_pipeline_status()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
