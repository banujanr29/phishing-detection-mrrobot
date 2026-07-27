"""Generate email preprocessing milestone documentation, figures, and PDF."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
REPORTS_EMAIL = ROOT / "reports" / "email"
PREPROC = ROOT / "reports" / "email_preprocessing"
PROCESSED = ROOT / "datasets" / "processed" / "emails"
DOCS = ROOT / "docs"
FIG_DOCS = DOCS / "report-figures" / "email"
FIG_REPORTS = REPORTS_EMAIL / "figures"
OUT_MD_REPORTS = REPORTS_EMAIL / "Milestone_Report_Email_Preprocessing_v1.md"
OUT_MD_DOCS = DOCS / "Project_Report_v18.md"
OUT_PDF = DOCS / "Project_Report_v18.pdf"
SUMMARY_JSON = PREPROC / "preprocessing_working_summary.json"

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v18"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "Email Pipeline — Dataset Study, PhishFuzzer Audit, and Preprocessing (NB01–NB02)"

TEAL = "#2F4F4F"
LIGHT = "#E8F1F1"
GREEN = "#E8F5E9"
BLUE = "#E3F2FD"
ORANGE = "#FFF3E0"
PURPLE = "#F3E5F5"
ACCENT = "#1565C0"
WARN = "#E65100"

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.45,
    }
)


def load_summary() -> dict:
    return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))


def _box(ax, x, y, w, h, text, fc=LIGHT, ec=TEAL, fs=10, weight="normal"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.6,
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
        fontsize=fs,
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
            linewidth=1.5,
            color=TEAL,
        )
    )


def save_fig(fig, name: str) -> None:
    for folder in (FIG_DOCS, FIG_REPORTS):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / name)
    plt.close(fig)


def fig_pipeline_flow() -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.set_title("Email preprocessing pipeline (Notebook 02) — deterministic stages", fontweight="bold", fontsize=15, pad=12)
    steps = [
        (0.2, 7.0, "Raw source\nverification\n(SHA-256)", BLUE),
        (2.0, 7.0, "PhishFuzzer\naudit manifest\n111/111 hashes", PURPLE),
        (3.8, 7.0, "Canonical\nrecords\n87,786 rows", LIGHT),
        (5.6, 7.0, "Semantic +\nquality flags", LIGHT),
        (7.4, 7.0, "Language\nevidence\n(no detector)", ORANGE),
        (9.2, 7.0, "Exact / norm\nduplicates", GREEN),
        (11.0, 7.0, "Cross-source\nconflict\nquarantine", ORANGE),
        (0.8, 4.6, "Safe duplicate\ncanonicalization\n3,224 groups", GREEN),
        (2.8, 4.6, "Near-dup\ncandidates\n34,575 within\n3,251 cross", BLUE),
        (5.2, 4.6, "Human review\nsample\n56 pairs\nseed=42", PURPLE),
        (7.6, 4.6, "Source-shortcut\n+ balance\ndiagnostics", LIGHT),
        (10.0, 4.6, "STOP\nNo campaign\nthreshold\nNo Candidate v1", ORANGE),
    ]
    xs = [0.2, 2.0, 3.8, 5.6, 7.4, 9.2, 11.0]
    for i in range(len(xs) - 1):
        _arrow(ax, xs[i] + 1.45, 7.55, xs[i + 1] + 0.05, 7.55)
    for x, y, text, fc in steps[:7]:
        _box(ax, x, y, 1.55, 1.2, text, fc=fc, fs=9)
    _arrow(ax, 11.75, 7.0, 1.55, 5.85)
    for x, y, text, fc in steps[7:]:
        _box(ax, x, y, 1.85, 1.35, text, fc=fc, fs=9)
    ax.text(7.0, 0.8, "Parallel URL pipeline untouched · Raw email files immutable · No balancing / splits / training", ha="center", fontsize=11, color=TEAL)
    save_fig(fig, "email_pipeline_flow.png")


def fig_record_counts(summary: dict) -> None:
    counts = summary["record_counts_by_source"]
    labels = list(counts.keys())
    values = [counts[k] for k in labels]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.barh(labels, values, color=ACCENT, edgecolor="white", height=0.65)
    ax.set_xlabel("Canonical working records")
    ax.set_title("Record counts by source dataset (87,786 total)", fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 400, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=10)
    ax.set_xlim(0, max(values) * 1.12)
    ax.grid(axis="x", alpha=0.25)
    save_fig(fig, "email_record_counts_by_source.png")


def fig_provisional_pools(summary: dict) -> None:
    pools = summary["provisional_pool_counts"]
    labels = list(pools.keys())
    values = [pools[k] for k in labels]
    colors_list = [GREEN if v > 0 and "POOL" in k else ORANGE if "REVIEW" in k or "QUARANTINE" in k else LIGHT for k, v in zip(labels, values)]
    fig, ax = plt.subplots(figsize=(12, 7))
    y = np.arange(len(labels))
    bars = ax.barh(y, values, color=colors_list, edgecolor=TEAL, linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([l.replace("_", " ") for l in labels], fontsize=10)
    ax.set_xlabel("Provisional count (canonical records)")
    ax.set_title("Working pool composition — not frozen Candidate v1", fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 500, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=10)
    ax.set_xlim(0, max(values) * 1.1)
    ax.grid(axis="x", alpha=0.25)
    save_fig(fig, "email_provisional_pools.png")


def fig_audit_categories(summary: dict) -> None:
    cats = summary["audit_validation"]["category_counts"]
    labels = list(cats.keys())
    values = [cats[k] for k in labels]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(labels, values, color=PURPLE, edgecolor=TEAL)
    ax.set_ylabel("Audited non-Nazario PhishFuzzer rows")
    ax.set_title("PhishFuzzer forensic audit categories (111 records, manifest frozen)", fontweight="bold")
    ax.tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, str(val), ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "email_phishfuzzer_audit_categories.png")


def fig_near_dup_distribution(summary: dict) -> None:
    within = summary["within_near_duplicate_distribution"]
    cross = summary["cross_near_duplicate_distribution"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, label, data, color in [
        (axes[0], "Within-source candidates", within, ACCENT),
        (axes[1], "Cross-source candidates (review only)", cross, WARN),
    ]:
        qs = [data["quantiles"]["0.0"], data["quantiles"]["0.25"], data["quantiles"]["0.5"], data["quantiles"]["0.75"], data["quantiles"]["1.0"]]
        ax.bar(["Min", "Q25", "Median", "Q75", "Max"], qs, color=color, edgecolor=TEAL)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Jaccard similarity")
        ax.set_title(f"{label}\n(n = {data['count']:,})", fontweight="bold")
        for i, v in enumerate(qs):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Near-duplicate candidate similarity distributions (generation threshold = 0.30)", fontweight="bold", y=1.02)
    save_fig(fig, "email_near_dup_similarity.png")


def fig_balance(summary: dict) -> None:
    bal = summary["balance_diagnostics"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    neg = bal["negative_source_composition"]
    axes[0].pie(
        neg.values(),
        labels=[f"{k}\n({v:,})" for k, v in neg.items()],
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    axes[0].set_title(f"Negative source share\n(largest: {bal['largest_negative_source']} = {bal['largest_negative_source_share']:.1%})", fontweight="bold")

    leg_spam = bal["legitimate_vs_spam"]
    axes[1].bar(["Legitimate", "Spam"], [leg_spam["legitimate"], leg_spam["spam"]], color=[GREEN, ORANGE], edgecolor=TEAL)
    axes[1].set_title("Negative semantic balance (canonical records)", fontweight="bold")
    axes[1].set_ylabel("Count")
    for i, v in enumerate([leg_spam["legitimate"], leg_spam["spam"]]):
        axes[1].text(i, v + 800, f"{v:,}", ha="center", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    save_fig(fig, "email_balance_diagnostics.png")


def fig_language_und() -> None:
    und = pd.read_csv(PREPROC / "language_und_by_source.csv")
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(und["source_dataset"], und["count"], color=ORANGE, edgecolor=TEAL)
    ax.set_xlabel("Records with language = und")
    ax.set_title("Language uncertainty by source (REVIEW_REQUIRED under current policy)", fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, und["count"]):
        ax.text(bar.get_width() + 300, bar.get_y() + bar.get_height() / 2, f"{int(val):,}", va="center", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    save_fig(fig, "email_language_und_by_source.png")


def fig_disposition(summary: dict) -> None:
    pools = summary["provisional_pool_counts"]
    mapping = {
        "ELIGIBLE (pools)": pools["REAL_PHISHING_POOL"] + pools["SUPPLEMENTARY_PHISHING_POOL"] + pools["LEGITIMATE_POOL"] + pools["SPAM_HARD_NEGATIVE_POOL"],
        "REVIEW_REQUIRED": pools["REVIEW_REQUIRED"],
        "EXCLUDED": pools["EXCLUDED"],
        "QUARANTINED": pools["QUARANTINED"],
        "HOLDOUT / AUX": pools["FRAUD_OOD_POOL"] + pools["AUXILIARY_VALIDATION"],
    }
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.pie(
        mapping.values(),
        labels=[f"{k}\n({v:,})" for k, v in mapping.items()],
        autopct="%1.1f%%",
        startangle=140,
        textprops={"fontsize": 10},
    )
    ax.set_title("Disposition summary across canonical records", fontweight="bold")
    save_fig(fig, "email_disposition_summary.png")


def generate_figures(summary: dict) -> list[str]:
    fig_pipeline_flow()
    fig_record_counts(summary)
    fig_provisional_pools(summary)
    fig_audit_categories(summary)
    fig_near_dup_distribution(summary)
    fig_balance(summary)
    fig_language_und()
    fig_disposition(summary)
    return sorted(p.name for p in FIG_REPORTS.glob("*.png"))


def build_markdown(summary: dict, figure_names: list[str]) -> str:
    pools = summary["provisional_pool_counts"]
    audit = summary["audit_validation"]
    stop = summary["stop_condition"]
    return f"""# Email Pipeline Milestone Report v1

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** Email modality — Dataset Study (NB01), PhishFuzzer forensic audit, Preprocessing (NB02)  
**Date (UTC):** {REPORT_DATE}  
**Author:** Banujan Ravishankar  
**Status:** {stop['status']}

---

## 1. Executive Summary

This milestone establishes the **email modality** as a parallel research pipeline, independent of the completed URL adaptive-learning arc (Experiments A–G, Notebook 14). Work spans three controlled phases:

1. **Notebook 01** — Read-only inventory of eight canonical email sources (87,786 rows total), native label semantics, field availability, and Nazario ↔ PhishFuzzer overlap measurement.
2. **PhishFuzzer forensic audit** — Manual semantic review of 111 non-Nazario `Type=Phishing` rows; decisions frozen in `email_phishfuzzer_audit_manifest_v1.csv` (SHA-256 verified, 111/111 content-hash matches).
3. **Notebook 02** — Leakage-safe corpus construction: canonical record manifest, duplicate analysis, near-duplicate candidate generation, and human-review artefacts. **Stops before** campaign threshold selection and **does not freeze** Email Corpus Candidate v1.

### Headline outcomes

| Metric | Value |
|--------|------:|
| Canonical working records | 87,786 |
| PhishFuzzer audit manifest hash matches | 111/111 |
| Supplementary phishing pool (ELIGIBLE, English CLEAR) | {pools['SUPPLEMENTARY_PHISHING_POOL']} |
| Records REVIEW_REQUIRED (language unknown) | {pools['REVIEW_REQUIRED']:,} |
| Within-source near-dup candidate pairs | {summary['within_near_duplicate_distribution']['count']:,} |
| Cross-source near-dup review pairs | {summary['cross_near_duplicate_distribution']['count']:,} |
| Human review sample pairs | {summary['near_duplicate_review_sample']['n_pairs']} |

---

## 2. Objectives Completed

1. Inventory and SHA-256 fingerprint all eight full-analysis email sources (Notebook 01).
2. Measure PhishFuzzer Nazario attribution (`conservative_normalize(Source).startswith('nazario')`).
3. Complete forensic audit of 111 non-Nazario PhishFuzzer phishing rows with frozen manifest.
4. Implement Notebook 02 preprocessing pipeline with deterministic fail-fast validation.
5. Construct canonical working manifest with provenance, semantics, quality flags, and duplicate metadata.
6. Generate near-duplicate candidates and stratified human-review sample (seed=42).
7. Produce source-shortcut and balance diagnostics without class balancing or train/test splits.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/emails/01_dataset_study.ipynb` | Dataset study (frozen) |
| `notebooks/emails/02_preprocessing.ipynb` | Preprocessing pipeline (executed) |
| `scripts/build_email_notebook_01_dataset_study.py` | NB01 builder |
| `scripts/build_email_notebook_02_preprocessing.py` | NB02 builder |
| `src/email_pipeline/preprocessing.py` | Email-only preprocessing logic |
| `datasets/processed/emails/email_phishfuzzer_audit_manifest_v1.csv` | Frozen PhishFuzzer audit |
| `datasets/processed/emails/email_record_manifest_v1_working.csv` | Working record manifest |
| `datasets/processed/emails/email_duplicate_groups_v1_working.csv` | Duplicate relationships |
| `datasets/processed/emails/email_cross_source_review_v1.csv` | Cross-source review cases |
| `datasets/processed/emails/email_near_duplicate_review_sample_v1.csv` | Human threshold-validation sample |
| `reports/email_dataset_study/*` | NB01 analytical reports |
| `reports/email_preprocessing/*` | NB02 summary reports |
| `reports/email/Milestone_Report_Email_Preprocessing_v1.md` | This milestone report |
| `reports/email/figures/*.png` | Milestone figures |
| `docs/Project_Report_v18.md` / `.pdf` | Versioned project report |
| `docs/report-figures/email/*.png` | Dissertation-ready figures |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| *(none in URL pipeline)* | URL notebooks, models, FE, DDAP, and adaptive-learning code **untouched** |

Raw files under `datasets/raw/emails/` remain **immutable**.

---

## 5. Technical Implementation

### 5.1 Pipeline order (Notebook 02)

Raw verification → audit manifest validation → canonical records → semantic mapping → quality flags → language evidence → exact/normalized duplicates → cross-source conflict quarantine → safe canonicalization → near-duplicate candidates → diagnostics → **STOP**.

### 5.2 Canonical record schema

Each record preserves original text and carries: `email_id`, `source_dataset`, `semantic_class`, `candidate_binary_label`, `provenance_type`, `language` + evidence source, `quality_flags` (JSON array), content hashes, duplicate group IDs, and disposition fields.

### 5.3 Duplicate normalization (`email_dup_norm_v1`)

NFKC → casefold → CRLF normalize → collapse whitespace → strip. Applied only for duplicate analysis; original text unchanged.

### 5.4 Near-duplicate candidate generation (`email_near_dup_candidates_v1`)

- 5-word shingle sets on normalized subject+body
- Rare-shingle inverted index (document frequency ≤ 8)
- Jaccard similarity; candidate floor **0.30** (not final campaign threshold)
- Cross-source fuzzy matches: **REVIEW ONLY** (`CROSS_SOURCE_NEAR_DUP_REVIEW`)
- No additional dependencies beyond pandas/numpy/matplotlib

### 5.5 PhishFuzzer audit manifest

| Category | Count |
|----------|------:|
| CLEAR_PHISHING | {audit['category_counts']['CLEAR_PHISHING']} |
| LIKELY_PHISHING | {audit['category_counts']['LIKELY_PHISHING']} |
| GENERIC_SCAM_OR_FRAUD | {audit['category_counts']['GENERIC_SCAM_OR_FRAUD']} |
| GENERIC_SPAM | {audit['category_counts']['GENERIC_SPAM']} |
| LEGITIMATE_OR_ARTIFACT | {audit['category_counts']['LEGITIMATE_OR_ARTIFACT']} |

File SHA-256: `{audit['file_sha256']}`

---

## 6. Research Decisions

1. **Evidence-based provenance** — No blanket `real_world` labels; Nazario-derived PhishFuzzer rows marked `derived_from_source` and excluded as non-independent.
2. **Conservative language policy** — No language-detection package; PhishFuzzer uses explicit `Language` metadata; other sources default to `und` + `REVIEW_REQUIRED`.
3. **Cross-source semantic conflicts** — Mandatory quarantine for incompatible semantics; zero normalized-hash conflicts observed in current corpus.
4. **No balancing** — Natural eligible counts reported; no undersampling, SMOTE, or synthetic duplication.
5. **Human-review gate** — Campaign threshold and Candidate v1 freeze deferred until near-duplicate sample is labelled.

---

## 7. Challenges Encountered

1. **Near-duplicate scalability** — Initial MinHash block all-pairs approach hung on 87k records (CEAS-08).
2. **Memory pressure** — Early `iterrows()` on large CSVs triggered allocation failures on Windows.
3. **Language uncertainty at scale** — 84,491 records lack defensible English evidence under current project documentation.
4. **Stdlib naming conflict** — Initial `src/email/` package collided with Python's built-in `email` module.

---

## 8. Solutions Implemented

1. Replaced blocking with **rare-shingle inverted index** + pair cap; runtime ~173s end-to-end.
2. Switched record construction to **`to_dict('records')`** iteration.
3. Documented language gap as explicit **REVIEW_REQUIRED** rather than heuristic guessing.
4. Renamed package to **`src/email_pipeline/`**.

---

## 9. Figures

Figures stored in `reports/email/figures/` and `docs/report-figures/email/`:

{chr(10).join(f'- `{name}`' for name in figure_names)}

---

## 10. Next Development Tasks

1. **Human review:** Label `email_near_duplicate_review_sample_v1.csv` (`human_review_label` column).
2. **Select campaign threshold** from empirical similarity distributions.
3. **Resolve language policy** for English-negative corpora (source documentation or approved detector).
4. **Approve/reject** Nazario artifact rule (`nazario_artifact_v1_dont_delete_folder`, 2 matches).
5. **Freeze Email Corpus Candidate v1** after above decisions (Notebook 03 scope).
6. Feature engineering and baseline model development (subsequent notebooks).

---

## 11. Version History

| Report | Scope |
|--------|-------|
| NB01 + audit | Dataset study + PhishFuzzer forensic audit manifest v1 |
| NB02 | Preprocessing working artefacts + human-review stop |
| `Milestone_Report_Email_Preprocessing_v1` | This document |
| `Project_Report_v18` | Versioned PDF milestone (email modality) |

---

## 12. Stop Condition (Notebook 02)

```
DETERMINISTIC PREPROCESSING STAGES: {stop['deterministic_preprocessing_stages']}
NEAR-DUPLICATE CANDIDATES: {stop['near_duplicate_candidates']}
HUMAN REVIEW SAMPLE: {stop['human_review_sample']}
FINAL CAMPAIGN THRESHOLD: {stop['final_campaign_threshold']}
FINAL CAMPAIGN GROUPING: {stop['final_campaign_grouping']}
EMAIL CORPUS CANDIDATE V1: {stop['email_corpus_candidate_v1']}
STATUS: {stop['status']}
```
"""


def write_markdown(summary: dict, figure_names: list[str]) -> None:
    md = build_markdown(summary, figure_names)
    REPORTS_EMAIL.mkdir(parents=True, exist_ok=True)
    OUT_MD_REPORTS.write_text(md, encoding="utf-8")
    OUT_MD_DOCS.write_text(md.replace("Email Pipeline Milestone Report v1", f"Project Report {VERSION}"), encoding="utf-8")
    print("Wrote", OUT_MD_REPORTS)
    print("Wrote", OUT_MD_DOCS)


def pdf_styles():
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(name="CoverTitle", parent=base["Title"], fontSize=14, leading=18, alignment=TA_CENTER, spaceAfter=10))
    base.add(ParagraphStyle(name="CoverSub", parent=base["Normal"], fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=4))
    base.add(ParagraphStyle(name="H1Custom", parent=base["Heading1"], fontSize=13, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1f3333")))
    base.add(ParagraphStyle(name="BodyJust", parent=base["Normal"], fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=6))
    base.add(ParagraphStyle(name="Caption", parent=base["Normal"], fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#444444"), spaceAfter=8))
    return base


def p(style, text):
    return Paragraph(text.replace("\n", "<br/>"), style)


def build_pdf(summary: dict, figure_names: list[str]) -> None:
    s = pdf_styles()
    pools = summary["provisional_pool_counts"]
    story = []
    story.append(Spacer(1, 1.0 * inch))
    story.append(p(s["CoverTitle"], TITLE))
    story.append(p(s["CoverSub"], f"<b>Project Report {VERSION}</b>"))
    story.append(p(s["CoverSub"], MILESTONE))
    story.append(p(s["CoverSub"], f"Date (UTC): {REPORT_DATE}"))
    story.append(p(s["CoverSub"], "Author: Banujan Ravishankar"))
    story.append(PageBreak())

    story.append(p(s["H1Custom"], "1. Executive Summary"))
    story.append(p(s["BodyJust"],
        "This milestone documents the email modality pipeline: Notebook 01 dataset study, "
        "PhishFuzzer forensic audit of 111 non-Nazario phishing rows, and Notebook 02 "
        "leakage-safe preprocessing producing working artefacts for human review. "
        "The URL pipeline was not modified."))
    story.append(Table([
        ["Metric", "Value"],
        ["Working records", "87,786"],
        ["Audit hash matches", "111/111"],
        ["Supplementary phishing (ELIGIBLE)", str(pools["SUPPLEMENTARY_PHISHING_POOL"])],
        ["REVIEW_REQUIRED (language)", f"{pools['REVIEW_REQUIRED']:,}"],
        ["Near-dup pairs (within / cross)", "34,575 / 3,251"],
    ], [2.8 * inch, 3.2 * inch], style=TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ])))
    story.append(Spacer(1, 0.15 * inch))

    for fig_name, caption in [
        ("email_pipeline_flow.png", "Figure 1 — Deterministic preprocessing pipeline with human-review stop gate."),
        ("email_record_counts_by_source.png", "Figure 2 — Canonical record counts by source dataset."),
        ("email_provisional_pools.png", "Figure 3 — Provisional pool composition (not frozen Candidate v1)."),
        ("email_phishfuzzer_audit_categories.png", "Figure 4 — PhishFuzzer forensic audit category counts."),
        ("email_near_dup_similarity.png", "Figure 5 — Near-duplicate candidate similarity quantiles."),
        ("email_balance_diagnostics.png", "Figure 6 — Negative source and semantic balance."),
        ("email_language_und_by_source.png", "Figure 7 — Language uncertainty (und) by source."),
        ("email_disposition_summary.png", "Figure 8 — Disposition summary across canonical records."),
    ]:
        path = FIG_DOCS / fig_name
        if path.exists():
            story.append(Image(str(path), width=6.2 * inch, height=6.2 * inch * 0.55))
            story.append(p(s["Caption"], caption))
            story.append(Spacer(1, 0.1 * inch))

    story.append(PageBreak())
    story.append(p(s["H1Custom"], "10. Next Development Tasks"))
    story.append(ListFlowable([
        ListItem(p(s["BodyJust"], "Label near-duplicate review sample and select campaign threshold."), leftIndent=12),
        ListItem(p(s["BodyJust"], "Resolve language-evidence policy for English corpus v1."), leftIndent=12),
        ListItem(p(s["BodyJust"], "Approve Nazario artifact rule (2 matches, review-only)."), leftIndent=12),
        ListItem(p(s["BodyJust"], "Freeze Email Corpus Candidate v1 in Notebook 03."), leftIndent=12),
    ], bulletType="bullet", start="•"))

    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, rightMargin=48, leftMargin=48, topMargin=48, bottomMargin=48)
    doc.build(story)
    print("Wrote", OUT_PDF)


def copy_preprocessing_reports() -> None:
    dest = REPORTS_EMAIL / "preprocessing_artifacts"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(PREPROC, dest)
    print("Copied preprocessing reports to", dest)


def main() -> None:
    summary = load_summary()
    figure_names = generate_figures(summary)
    write_markdown(summary, figure_names)
    build_pdf(summary, figure_names)
    copy_preprocessing_reports()
    manifest = {
        "milestone": "email_preprocessing_v1",
        "date_utc": REPORT_DATE,
        "report_markdown": str(OUT_MD_REPORTS.relative_to(ROOT)).replace("\\", "/"),
        "project_report_pdf": str(OUT_PDF.relative_to(ROOT)).replace("\\", "/"),
        "figures": [f"reports/email/figures/{n}" for n in figure_names],
        "stop_condition": summary["stop_condition"],
    }
    (REPORTS_EMAIL / "milestone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Done.")


if __name__ == "__main__":
    main()
