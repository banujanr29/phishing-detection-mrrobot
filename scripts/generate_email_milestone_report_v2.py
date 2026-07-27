"""Generate email milestone v2 documentation (EXP01, language integration, EXP02 annotation)."""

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
EXP01 = PREPROC / "experiments" / "exp01_nazario_language"
EXP02 = PREPROC / "experiments" / "exp02_campaign_grouping"
DOCS = ROOT / "docs"
FIG_DOCS = DOCS / "report-figures" / "email"
FIG_REPORTS = REPORTS_EMAIL / "figures"
OUT_MD_REPORTS = REPORTS_EMAIL / "Milestone_Report_Email_Language_and_EXP02_v2.md"
OUT_MD_DOCS = DOCS / "Project_Report_v19.md"
OUT_PDF = DOCS / "Project_Report_v19.pdf"
SUMMARY_JSON = PREPROC / "preprocessing_working_summary.json"
EXP01_JSON = EXP01 / "experiment_summary.json"
EXP02_JSON = EXP02 / "experiment_summary.json"
PAIR_REVIEW_JSON = EXP02 / "pair_review_summary.json"

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v19"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "Email Pipeline — EXP01 Language Validation, Policy Integration, EXP02 Pair Annotation"

TEAL = "#2F4F4F"
LIGHT = "#E8F1F1"
GREEN = "#E8F5E9"
BLUE = "#E3F2FD"
ORANGE = "#FFF3E0"
PURPLE = "#F3E5F5"
ACCENT = "#1565C0"
WARN = "#E65100"
RED = "#FFEBEE"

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


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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


def fig_milestone_timeline() -> None:
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.set_title("Email pipeline milestones since Project Report v18", fontweight="bold", fontsize=15, pad=14)
    milestones = [
        (0.3, 2.2, "v18\nNB01 + audit\nNB02 preprocessing\n78,601 REVIEW_REQUIRED", BLUE),
        (3.0, 2.2, "EXP_EMAIL_01\nLingua 2.1.1\nQC + manifest freeze\n1,565 Nazario", PURPLE),
        (5.7, 2.2, "NB02 language\npolicy v2\nREVIEW_REQUIRED → 1\n1,493 positives", GREEN),
        (8.4, 2.2, "EXP_EMAIL_02\n600 candidates\n142-pair sample\nseed=42", ORANGE),
        (11.1, 2.2, "EXP02 annotation\n114 same-template\nThreshold pending", LIGHT),
    ]
    xs = [0.3, 3.0, 5.7, 8.4, 11.1]
    for i in range(len(xs) - 1):
        _arrow(ax, xs[i] + 2.35, 2.8, xs[i + 1] + 0.05, 2.8)
    for (x, y, text, fc) in milestones:
        _box(ax, x, y, 2.35, 1.35, text, fc=fc, fs=9)
    ax.text(7.0, 0.6, "URL pipeline untouched · Raw data immutable · No Corpus v1 · No model training", ha="center", fontsize=11, color=TEAL)
    save_fig(fig, "email_milestone_timeline_v19.png")


def fig_exp01_language_decisions(exp01: dict) -> None:
    counts = exp01["frozen_manifest"]["decision_distribution"]
    labels = ["ENGLISH", "NON_ENGLISH", "UNRESOLVED"]
    values = [counts[k] for k in labels]
    colors_list = [GREEN, ORANGE, RED]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, values, color=colors_list, edgecolor=TEAL, linewidth=1.2)
    ax.set_ylabel("Nazario records")
    ax.set_title("EXP_EMAIL_01 — frozen Nazario language manifest (n = 1,565)", fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 12, str(val), ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.12)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.5, 0.92, "Policy: exp01_policy_v1 · Detector: Lingua 2.1.1 · SHA frozen", transform=ax.transAxes, fontsize=10, color=TEAL)
    save_fig(fig, "email_exp01_language_decisions.png")


def fig_review_required_reduction(summary: dict) -> None:
    before = summary.get("previous_review_required_count", 78601)
    after = summary["provisional_pool_counts"]["REVIEW_REQUIRED"]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(["Before language\npolicy v2", "After language\npolicy v2"], [before, after], color=[ORANGE, GREEN], edgecolor=TEAL, width=0.55)
    ax.set_ylabel("Records with REVIEW_REQUIRED disposition")
    ax.set_title("Language-evidence resolution across working manifest", fontweight="bold")
    for bar, val in zip(bars, [before, after]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(before * 0.01, 50), f"{val:,}", ha="center", fontsize=13, fontweight="bold")
    ax.set_ylim(0, before * 1.15)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.5, 0.05, f"Remaining REVIEW_REQUIRED: nazario system-artifact record (nazario:000069)", transform=ax.transAxes, ha="center", fontsize=10, color=TEAL)
    save_fig(fig, "email_review_required_reduction.png")


def fig_provisional_pools_v2(summary: dict) -> None:
    pools = summary["provisional_pool_counts"]
    focus = {
        "REAL_PHISHING_POOL": pools["REAL_PHISHING_POOL"],
        "SUPPLEMENTARY_PHISHING_POOL": pools["SUPPLEMENTARY_PHISHING_POOL"],
        "LEGITIMATE_POOL": pools["LEGITIMATE_POOL"],
        "SPAM_HARD_NEGATIVE_POOL": pools["SPAM_HARD_NEGATIVE_POOL"],
        "REVIEW_REQUIRED": pools["REVIEW_REQUIRED"],
        "EXCLUDED": pools["EXCLUDED"],
    }
    labels = list(focus.keys())
    values = list(focus.values())
    fig, ax = plt.subplots(figsize=(12, 7))
    y = np.arange(len(labels))
    colors_list = [GREEN if "POOL" in k and "REVIEW" not in k else ORANGE if "REVIEW" in k or "EXCLUDED" in k else LIGHT for k in labels]
    bars = ax.barh(y, values, color=colors_list, edgecolor=TEAL, linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([l.replace("_", " ") for l in labels], fontsize=10)
    ax.set_xlabel("Canonical records")
    ax.set_title("Working pool composition after language policy v2 (not frozen Corpus v1)", fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 400, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=10)
    ax.set_xlim(0, max(values) * 1.12)
    ax.grid(axis="x", alpha=0.25)
    pos_total = pools["REAL_PHISHING_POOL"] + pools["SUPPLEMENTARY_PHISHING_POOL"]
    neg_total = pools["LEGITIMATE_POOL"] + pools["SPAM_HARD_NEGATIVE_POOL"]
    ratio = pos_total / neg_total if neg_total else 0
    ax.text(0.98, 0.02, f"Provisional P:N ≈ {ratio:.4f} ({pos_total:,}:{neg_total:,})", transform=ax.transAxes, ha="right", fontsize=10, color=TEAL)
    save_fig(fig, "email_provisional_pools_v2.png")


def fig_exp02_similarity_distribution(exp02: dict) -> None:
    sim = exp02["similarity_distribution"]
    thresholds = [0.3, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    counts = [sim["candidate_pair_count"] if t == 0.3 else sim["counts_at_or_above_threshold"].get(str(t), 0) for t in thresholds]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar([f"≥{t:.2f}" for t in thresholds], counts, color=ACCENT, edgecolor=TEAL)
    ax.set_ylabel("Candidate pair count (positive universe)")
    ax.set_title("EXP_EMAIL_02 — Jaccard similarity distribution (600 pairs at ≥ 0.30)", fontweight="bold")
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8, str(val), ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.12)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.5, 0.92, f"Median = {sim['median']:.3f} · Max = {sim['max']:.3f} · Threshold NOT selected", transform=ax.transAxes, ha="center", fontsize=10, color=TEAL)
    save_fig(fig, "email_exp02_similarity_distribution.png")


def fig_exp02_annotation_labels(pair_review: dict) -> None:
    counts = pair_review["label_counts"]
    labels = ["SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE", "NOT_RELATED", "AMBIGUOUS"]
    values = [counts.get(k, 0) for k in labels]
    colors_list = [GREEN, BLUE, ORANGE, PURPLE]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar([l.replace("_", "\n") for l in labels], values, color=colors_list, edgecolor=TEAL)
    ax.set_ylabel("Annotated pairs (n = 142)")
    ax.set_title("EXP02 reference pair annotations — content-based labels", fontweight="bold")
    for bar, val in zip(bars, values):
        if val:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, str(val), ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.15 if max(values) else 1)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "email_exp02_annotation_labels.png")


def fig_exp02_annotation_by_band(pair_review: dict) -> None:
    by_band = pair_review["label_counts_by_similarity_band"]
    bands = ["lower_control", "borderline", "moderate_high", "high", "very_high"]
    label_order = ["SAME_TEMPLATE_STRONG", "RELATED_TEMPLATE", "NOT_RELATED", "AMBIGUOUS"]
    colors_map = {
        "SAME_TEMPLATE_STRONG": "#2E7D32",
        "RELATED_TEMPLATE": "#1565C0",
        "NOT_RELATED": "#E65100",
        "AMBIGUOUS": "#7B1FA2",
    }
    data = {label: [by_band.get(label, {}).get(band, 0) for band in bands] for label in label_order}
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bottom = np.zeros(len(bands))
    x = np.arange(len(bands))
    for label in label_order:
        vals = np.array(data[label])
        ax.bar(x, vals, bottom=bottom, label=label.replace("_", " "), color=colors_map[label], edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace("_", " ") for b in bands], rotation=0)
    ax.set_ylabel("Pair count")
    ax.set_title("Reference annotations by similarity band (stratified sample, seed=42)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "email_exp02_annotation_by_band.png")


def fig_exp02_workflow() -> None:
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("EXP02 pair-review annotation methodology (threshold-blind)", fontweight="bold", fontsize=15, pad=12)
    steps = [
        (0.4, 5.5, "Frozen sample\n142 pairs\nseed=42", BLUE),
        (2.5, 5.5, "Load full\nsubject/body\nfrom manifest", LIGHT),
        (4.6, 5.5, "Content-based\nlabel assignment\n4 classes", GREEN),
        (6.7, 5.5, "pair_review_\nannotated_v1.csv\n142 rows", PURPLE),
        (8.8, 5.5, "Quality audit\noutlier cases\nretained", ORANGE),
        (10.9, 5.5, "STOP\nNo threshold\nNo leakage groups", RED),
        (2.5, 2.3, "Jaccard score\nretained for\nlater evaluation", LIGHT),
        (6.7, 2.3, "NOT used as\nannotation\nground truth", WARN),
    ]
    xs = [0.4, 2.5, 4.6, 6.7, 8.8, 10.9]
    for i in range(len(xs) - 1):
        _arrow(ax, xs[i] + 1.75, 6.1, xs[i + 1] + 0.05, 6.1)
    for x, y, text, fc in steps[:6]:
        _box(ax, x, y, 1.75, 1.2, text, fc=fc, fs=9)
    for x, y, text, fc in steps[6:]:
        _box(ax, x, y, 2.0, 1.0, text, fc=fc, fs=9)
    _arrow(ax, 5.45, 5.5, 5.45, 3.35)
    ax.text(7.0, 0.8, "Next: quantitative threshold validation against reference labels", ha="center", fontsize=11, color=TEAL)
    save_fig(fig, "email_exp02_annotation_workflow.png")


def generate_figures(summary: dict, exp01: dict, exp02: dict, pair_review: dict) -> list[str]:
    fig_milestone_timeline()
    fig_exp01_language_decisions(exp01)
    fig_review_required_reduction(summary)
    fig_provisional_pools_v2(summary)
    fig_exp02_similarity_distribution(exp02)
    fig_exp02_annotation_labels(pair_review)
    fig_exp02_annotation_by_band(pair_review)
    fig_exp02_workflow()
    new_names = [
        "email_milestone_timeline_v19.png",
        "email_exp01_language_decisions.png",
        "email_review_required_reduction.png",
        "email_provisional_pools_v2.png",
        "email_exp02_similarity_distribution.png",
        "email_exp02_annotation_labels.png",
        "email_exp02_annotation_by_band.png",
        "email_exp02_annotation_workflow.png",
    ]
    return new_names


def build_markdown(summary: dict, exp01: dict, exp02: dict, pair_review: dict, figure_names: list[str]) -> str:
    pools = summary["provisional_pool_counts"]
    exp01_counts = exp01["frozen_manifest"]["decision_distribution"]
    ann = pair_review["label_counts"]
    pos_total = pools["REAL_PHISHING_POOL"] + pools["SUPPLEMENTARY_PHISHING_POOL"]
    neg_total = pools["LEGITIMATE_POOL"] + pools["SPAM_HARD_NEGATIVE_POOL"]
    return f"""# Email Pipeline Milestone Report v2

**Project:** Adaptive Phishing Detection Framework  
**Milestone:** EXP01 Nazario language validation, Notebook 02 language policy integration, EXP02 campaign grouping pair annotation  
**Date (UTC):** {REPORT_DATE}  
**Author:** Banujan Ravishankar  
**Status:** PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING

---

## 1. Executive Summary

Since **Project Report v18** (Notebook 01 dataset study, PhishFuzzer audit, initial Notebook 02 preprocessing), the email modality advanced through four controlled stages without modifying the URL pipeline or freezing Email Corpus v1:

1. **EXP_EMAIL_01** — Validated Lingua 2.1.1 on 1,565 Nazario records; quality-control review of flagged cases; frozen language manifest.
2. **Notebook 02 language policy v2** — Integrated frozen EXP01 manifest and source-level English policies; reduced `REVIEW_REQUIRED` from 78,601 to **1** (system-artifact record only).
3. **EXP_EMAIL_02 (phase 1)** — Generated 600 near-duplicate candidate pairs among 1,493 provisional positives; froze stratified 142-pair review sample (seed=42).
4. **EXP_EMAIL_02 (annotation)** — Applied content-based reference labels to all 142 pairs; **no campaign threshold selected**.

### Headline outcomes

| Metric | Value |
|--------|------:|
| Nazario language manifest (frozen) | 1,565 rows |
| Nazario ENGLISH / NON_ENGLISH / UNRESOLVED | {exp01_counts['ENGLISH']} / {exp01_counts['NON_ENGLISH']} / {exp01_counts['UNRESOLVED']} |
| REVIEW_REQUIRED (before → after policy v2) | 78,601 → {pools['REVIEW_REQUIRED']} |
| Provisional positives (real + supplementary) | {pos_total:,} |
| Eligible negatives (legitimate + spam hard-negative) | {neg_total:,} |
| Provisional P:N ratio | {pos_total / neg_total:.4f} |
| EXP02 candidate pairs (Jaccard ≥ 0.30) | {exp02['similarity_distribution']['candidate_pair_count']} |
| Annotated reference pairs | 142 |
| SAME_TEMPLATE_STRONG / RELATED / AMBIGUOUS | {ann['SAME_TEMPLATE_STRONG']} / {ann['RELATED_TEMPLATE']} / {ann['AMBIGUOUS']} |

---

## 2. Objectives Completed

1. Validate and freeze Nazario language evidence (EXP01: detector validation, QC review, pending-case resolution, manifest freeze).
2. Integrate `email_language_policy_v2` into Notebook 02 without altering raw data or PhishFuzzer audit manifest.
3. Regenerate working manifest with updated language evidence and pool accounting.
4. Run EXP02 candidate generation on provisional positive population only.
5. Freeze stratified 142-pair review sample for independent reference annotation.
6. Annotate all 142 pairs with content-based template-relationship labels (Jaccard retained but not used as ground truth).
7. Document system-artifact review for `nazario:000069` (recommendation: EXCLUDE_SYSTEM_ARTIFACT).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/email_pipeline/experiments/exp01_nazario_language.py` | EXP01 detector validation |
| `src/email_pipeline/experiments/exp01_nazario_review.py` | EXP01 QC review stage |
| `src/email_pipeline/experiments/exp01_nazario_finalize.py` | EXP01 manifest freeze |
| `src/email_pipeline/experiments/exp02_campaign_grouping.py` | EXP02 candidate generation + sampling |
| `src/email_pipeline/experiments/exp02_pair_annotation.py` | EXP02 reference annotation stage |
| `notebooks/emails/experiments/exp01_nazario_language_validation.ipynb` | EXP01 notebook |
| `notebooks/emails/experiments/exp02_campaign_grouping_validation.ipynb` | EXP02 notebook |
| `scripts/build_email_notebook_exp01_nazario_language.py` | EXP01 notebook builder |
| `scripts/build_email_notebook_exp02_campaign_grouping.py` | EXP02 notebook builder |
| `reports/email_preprocessing/experiments/exp01_nazario_language/*` | EXP01 artefacts |
| `reports/email_preprocessing/experiments/exp02_campaign_grouping/*` | EXP02 artefacts |
| `reports/email_preprocessing/language_policy_integration_summary.md` | NB02 integration report |
| `reports/email/Milestone_Report_Email_Language_and_EXP02_v2.md` | This milestone report |
| `docs/Project_Report_v19.md` / `.pdf` | Versioned project report |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/email_pipeline/preprocessing.py` | `email_language_policy_v2`, EXP01 manifest join, pool accounting |
| `notebooks/emails/02_preprocessing.ipynb` | Re-executed after language integration |
| `datasets/processed/emails/email_record_manifest_v1_working.csv` | Regenerated (SHA-256: `{summary['working_manifest_integrity']['sha256']}`) |
| `reports/email_preprocessing/preprocessing_working_summary.json` | Updated pool counts and stop condition |
| `reports/email_preprocessing/experiments/exp02_campaign_grouping/experiment_summary.json` | Annotation stage metadata |
| `reports/email_preprocessing/experiments/exp02_campaign_grouping/methodology.md` | Annotation criteria section |

**Untouched:** URL pipeline, raw email files, PhishFuzzer audit manifest, EXP01 frozen manifest content, Notebook 01.

---

## 5. Technical Implementation

### 5.1 EXP_EMAIL_01 — Nazario language validation

- **Detector:** Lingua 2.1.1 (`lingua-language-detector`)
- **Input preprocessing:** `exp01_detector_input_v1` (RFC2047 decode, conservative normalization)
- **Policy:** `exp01_policy_v1` — English if confidence ≥ 0.70
- **Stages:** input verification → dependency gate → detector run → confidence policy analysis → QC review (105 flagged) → pending resolution (29 cases) → manifest freeze
- **Frozen manifest:** `nazario_language_manifest_v1.csv` (SHA-256: `{exp01['frozen_manifest']['sha256']}`)

### 5.2 Notebook 02 language policy integration

| Source | Policy |
|--------|--------|
| Nazario | Per-record EXP01 frozen manifest |
| PhishFuzzer | Explicit `Language` metadata |
| SpamAssassin, CEAS-08, Ling, Enron ham | Source-level English (documented) |
| Enron spam | Blocked (`ENRON_SPAM_LANGUAGE_NOT_APPROVED`) |

Working manifest SHA-256: `{summary['working_manifest_integrity']['sha256']}`

### 5.3 EXP_EMAIL_02 — Campaign grouping validation

**Phase 1 — Candidate generation (positive universe n = 1,493):**

- Same near-duplicate method as Notebook 02 (`email_near_dup_candidates_v1`)
- 600 candidate pairs at Jaccard ≥ 0.30; median 0.625; max 1.0
- Stratified 142-pair frozen sample (`pair_review_sample.csv`, seed=42)

**Phase 2 — Reference annotation (`exp02_pair_annotation_v1`):**

| Label | Count |
|-------|------:|
| SAME_TEMPLATE_STRONG | {ann['SAME_TEMPLATE_STRONG']} |
| RELATED_TEMPLATE | {ann['RELATED_TEMPLATE']} |
| NOT_RELATED | {ann.get('NOT_RELATED', 0)} |
| AMBIGUOUS | {ann['AMBIGUOUS']} |

- Full subject/body loaded from working manifest
- Jaccard score preserved for blind threshold evaluation only
- Annotated artefact SHA-256: `{pair_review['annotated_artifact']['sha256']}`

---

## 6. Research Decisions

1. **Separate experiment from production** — EXP01/EXP02 live under `reports/email_preprocessing/experiments/`; production Notebook 02 logic updated only after EXP01 freeze authorization.
2. **Conservative language resolution** — No heuristic English assignment; 6 Nazario records remain UNRESOLVED and are excluded.
3. **Threshold-blind annotation** — Reference labels derived from content structure; prevents circular threshold validation.
4. **LEAKAGE_GROUP terminology** — Proposed for validated template groups; no real-world campaign attribution claimed.
5. **System artifact deferred** — `nazario:000069` flagged; integration deferred to post-threshold stage.

---

## 7. Challenges Encountered

1. **Scale of language uncertainty** — 78,601 records lacked defensible English evidence under v18 policy.
2. **RFC2047-encoded subjects** — 136 Nazario subjects required deterministic decoding before detection.
3. **Circular validation risk** — Stratified Jaccard bands required content-blind annotation discipline for EXP02.
4. **Short-template pairs** — Repeated password-expiry blocks showed low Jaccard despite identical template skeleton.
5. **Prior label detection bug** — NaN handling in prior-review inspection falsely reported threshold validation.

---

## 8. Solutions Implemented

1. Frozen EXP01 manifest + source-level policies reduced REVIEW_REQUIRED to a single system-artifact record.
2. Deterministic RFC2047 decoding under `exp01_detector_input_v1`; QC sample validated decoding quality.
3. Annotation module uses structural/content features (shared phrases, opening similarity) independent of Jaccard threshold.
4. Added same-subject + high opening-similarity rule for short repeated-block templates.
5. Fixed `inspect_prior_review_labels()` NaN handling in EXP02 module.

---

## 9. Figures

New figures in `reports/email/figures/` and `docs/report-figures/email/`:

{chr(10).join(f'- `{name}`' for name in figure_names)}

Prior v18 figures retained unchanged.

---

## 10. Next Development Tasks

1. **Quantitative threshold validation** — Evaluate candidate Jaccard thresholds against 142 reference annotations.
2. **False-merge / false-split analysis** — Especially lower-control SAME_TEMPLATE_STRONG pairs (29 pairs with Jaccard < 0.70).
3. **Transitive chaining review** — Connected-component risk under candidate thresholds.
4. **System artifact resolution** — Apply `EXCLUDE_SYSTEM_ARTIFACT` for `nazario:000069`.
5. **Leakage-group construction** — Only if threshold empirically supported.
6. **Email Corpus v1 freeze** — Separate authorization after grouping validation.
7. **Feature engineering and baseline training** — Subsequent notebooks only.

---

## 11. Version History

| Report | Scope |
|--------|-------|
| `Project_Report_v18` | NB01, PhishFuzzer audit, initial NB02 preprocessing |
| `Milestone_Report_Email_Preprocessing_v1` | v18 email milestone (preserved) |
| `Milestone_Report_Email_Language_and_EXP02_v2` | This document |
| `Project_Report_v19` | Versioned PDF milestone |

---

## 12. Stop Condition

```
EXP01_STATUS: COMPLETE
NAZARIO_LANGUAGE_POLICY: READY_FOR_INTEGRATION (integrated)
NOTEBOOK02_STATUS: LANGUAGE_POLICY_INTEGRATED
EXP02_STATUS: PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING
FINAL_CAMPAIGN_THRESHOLD: NOT_SELECTED
LEAKAGE_GROUPS: NOT_CONSTRUCTED
EMAIL CORPUS V1: NOT_FROZEN
```
"""


def write_markdown(summary: dict, exp01: dict, exp02: dict, pair_review: dict, figure_names: list[str]) -> None:
    md = build_markdown(summary, exp01, exp02, pair_review, figure_names)
    REPORTS_EMAIL.mkdir(parents=True, exist_ok=True)
    OUT_MD_REPORTS.write_text(md, encoding="utf-8")
    OUT_MD_DOCS.write_text(md.replace("Email Pipeline Milestone Report v2", f"Project Report {VERSION}"), encoding="utf-8")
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


def build_pdf(summary: dict, exp01: dict, exp02: dict, pair_review: dict, figure_names: list[str]) -> None:
    s = pdf_styles()
    pools = summary["provisional_pool_counts"]
    ann = pair_review["label_counts"]
    exp01_counts = exp01["frozen_manifest"]["decision_distribution"]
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
        "This milestone documents EXP01 Nazario language validation, Notebook 02 language policy "
        "integration (email_language_policy_v2), and EXP02 campaign-grouping reference annotation. "
        "The URL pipeline was not modified. No campaign threshold was selected."))
    pos = pools["REAL_PHISHING_POOL"] + pools["SUPPLEMENTARY_PHISHING_POOL"]
    neg = pools["LEGITIMATE_POOL"] + pools["SPAM_HARD_NEGATIVE_POOL"]
    story.append(Table([
        ["Metric", "Value"],
        ["Nazario ENGLISH / NON_ENGLISH / UNRESOLVED", f"{exp01_counts['ENGLISH']} / {exp01_counts['NON_ENGLISH']} / {exp01_counts['UNRESOLVED']}"],
        ["REVIEW_REQUIRED (before → after)", f"78,601 → {pools['REVIEW_REQUIRED']}"],
        ["Provisional positives", f"{pos:,}"],
        ["Eligible negatives", f"{neg:,}"],
        ["EXP02 annotated pairs", "142"],
        ["SAME_TEMPLATE_STRONG", str(ann["SAME_TEMPLATE_STRONG"])],
        ["EXP02 status", "PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING"],
    ], [2.8 * inch, 3.2 * inch], style=TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ])))
    story.append(Spacer(1, 0.15 * inch))

    captions = {
        "email_milestone_timeline_v19.png": "Figure 1 — Email pipeline milestones since v18.",
        "email_exp01_language_decisions.png": "Figure 2 — Frozen Nazario language manifest decisions.",
        "email_review_required_reduction.png": "Figure 3 — REVIEW_REQUIRED reduction after language policy v2.",
        "email_provisional_pools_v2.png": "Figure 4 — Working pool composition after integration.",
        "email_exp02_similarity_distribution.png": "Figure 5 — EXP02 candidate pair similarity counts.",
        "email_exp02_annotation_labels.png": "Figure 6 — Reference annotation label distribution.",
        "email_exp02_annotation_by_band.png": "Figure 7 — Annotations by similarity band.",
        "email_exp02_annotation_workflow.png": "Figure 8 — EXP02 threshold-blind annotation workflow.",
    }
    for idx, fig_name in enumerate(figure_names, start=1):
        path = FIG_DOCS / fig_name
        if path.exists():
            story.append(Image(str(path), width=6.2 * inch, height=6.2 * inch * 0.52))
            story.append(p(s["Caption"], captions.get(fig_name, f"Figure {idx} — {fig_name}")))
            story.append(Spacer(1, 0.08 * inch))

    story.append(PageBreak())
    story.append(p(s["H1Custom"], "10. Next Development Tasks"))
    story.append(ListFlowable([
        ListItem(p(s["BodyJust"], "Quantitative threshold validation against 142 reference annotations."), leftIndent=12),
        ListItem(p(s["BodyJust"], "False-merge and false-split analysis under candidate thresholds."), leftIndent=12),
        ListItem(p(s["BodyJust"], "Transitive chaining review and leakage-group construction if supported."), leftIndent=12),
        ListItem(p(s["BodyJust"], "Resolve system artifact nazario:000069 and freeze Email Corpus v1."), leftIndent=12),
    ], bulletType="bullet", start="•"))

    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, rightMargin=48, leftMargin=48, topMargin=48, bottomMargin=48)
    doc.build(story)
    print("Wrote", OUT_PDF)


def copy_artifacts() -> None:
    preproc_dest = REPORTS_EMAIL / "preprocessing_artifacts"
    if preproc_dest.exists():
        shutil.rmtree(preproc_dest)
    shutil.copytree(PREPROC, preproc_dest, ignore=shutil.ignore_patterns("experiments"))
    print("Copied preprocessing reports to", preproc_dest)

    for exp_name, src in [("exp01_nazario_language", EXP01), ("exp02_campaign_grouping", EXP02)]:
        dest = REPORTS_EMAIL / "experiment_artifacts" / exp_name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        print("Copied", src, "to", dest)


def main() -> None:
    summary = load_json(SUMMARY_JSON)
    exp01 = load_json(EXP01_JSON)
    exp02 = load_json(EXP02_JSON)
    pair_review = load_json(PAIR_REVIEW_JSON)
    figure_names = generate_figures(summary, exp01, exp02, pair_review)
    write_markdown(summary, exp01, exp02, pair_review, figure_names)
    build_pdf(summary, exp01, exp02, pair_review, figure_names)
    copy_artifacts()
    manifest = {
        "milestone": "email_language_and_exp02_v2",
        "date_utc": REPORT_DATE,
        "prior_milestone": "email_preprocessing_v1",
        "prior_project_report": "docs/Project_Report_v18.pdf",
        "report_markdown": str(OUT_MD_REPORTS.relative_to(ROOT)).replace("\\", "/"),
        "project_report_md": str(OUT_MD_DOCS.relative_to(ROOT)).replace("\\", "/"),
        "project_report_pdf": str(OUT_PDF.relative_to(ROOT)).replace("\\", "/"),
        "figures": [f"reports/email/figures/{n}" for n in figure_names],
        "experiment_artifacts": [
            "reports/email/experiment_artifacts/exp01_nazario_language",
            "reports/email/experiment_artifacts/exp02_campaign_grouping",
        ],
        "exp01_status": exp01.get("exp01_status", "COMPLETE"),
        "exp02_status": pair_review.get("exp02_status", "PAIR_REVIEW_COMPLETE_THRESHOLD_PENDING"),
        "notebook02_status": summary.get("stop_condition", {}).get("status", "LANGUAGE_POLICY_INTEGRATED"),
        "threshold_selected": None,
    }
    (REPORTS_EMAIL / "milestone_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Done.")


if __name__ == "__main__":
    main()
