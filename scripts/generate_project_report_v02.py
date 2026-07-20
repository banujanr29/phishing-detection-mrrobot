"""Generate docs/Project_Report_v02.pdf for the URL Dataset Study milestone."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIGS = ROOT / "reports" / "dataset-study"
OUT_PDF = DOCS / "Project_Report_v02.pdf"
OUT_MD = DOCS / "Project_Report_v02.md"

DOCS.mkdir(parents=True, exist_ok=True)

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v02"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "URL Dataset Study (Notebook 01)"


def styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=base["Title"],
            fontSize=18,
            leading=22,
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    base.add(
        ParagraphStyle(
            name="CoverSub",
            parent=base["Normal"],
            fontSize=11,
            leading=14,
            alignment=TA_CENTER,
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            name="H1Custom",
            parent=base["Heading1"],
            fontSize=14,
            spaceBefore=14,
            spaceAfter=8,
            textColor=colors.HexColor("#1f3333"),
        )
    )
    base.add(
        ParagraphStyle(
            name="BodyJust",
            parent=base["Normal"],
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY,
            spaceAfter=8,
        )
    )
    base.add(
        ParagraphStyle(
            name="BulletText",
            parent=base["Normal"],
            fontSize=10,
            leading=13,
            leftIndent=0,
        )
    )
    base.add(
        ParagraphStyle(
            name="Caption",
            parent=base["Normal"],
            fontSize=9,
            leading=11,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444444"),
            spaceAfter=12,
        )
    )
    return base


def bullets(items: list[str], style) -> ListFlowable:
    return ListFlowable(
        [ListItem(Paragraph(i, style), leftIndent=12, bulletColor=colors.HexColor("#2F4F4F")) for i in items],
        bulletType="bullet",
        start="•",
    )


def maybe_image(name: str, caption: str, sty, width=6.2 * inch) -> list:
    path = FIGS / name
    if not path.exists():
        return [Paragraph(f"<i>[Figure not found: {name}]</i>", sty["Caption"])]
    img = Image(str(path), width=width, height=width * 0.45)
    img.hAlign = "CENTER"
    return [img, Paragraph(caption, sty["Caption"])]


def build_markdown() -> str:
    return f"""# Project Report {VERSION}

**Project:** {TITLE}  
**Milestone:** {MILESTONE}  
**Date:** {REPORT_DATE} (UTC)  
**Branch:** `feature/url-pipeline`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone completed a research-grade, read-only **Dataset Study** for the URL phishing detection pipeline. The notebook `notebooks/urls/01_dataset_study.ipynb` analyses PhishTank verified phishing URLs and the Tranco top-domain list without modifying source files, without feature engineering, and without model training. The study establishes dataset quality, comparative structure, temporal suitability for adaptive learning, and an explicit preprocessing agenda for Notebook 02.

Supporting project foundations delivered in the same development window include Cursor research/coding rules, a comprehensive `.gitignore`, repository directory scaffolding with `.gitkeep` placeholders, and a pinned `requirements.txt`.

## 2. Objectives Completed

1. Implement a dissertation-suitable URL dataset study notebook with formal academic narrative.
2. Profile `datasets/raw/urls/phishtank.csv` and `datasets/raw/urls/tranco.csv` using modular helper functions.
3. Produce schema, quality, statistical, and timestamp analyses with evidence-backed findings.
4. Add research metadata, objectives, research questions, comparative tables, key findings, and next steps.
5. Generate reproducible figures under `reports/dataset-study/`.
6. Establish project governance artefacts (rules, ignore rules, folder layout, dependency pin file).

## 3. Files Added

| Path | Purpose |
|------|---------|
| `requirements.txt` | Pinned Python/scientific stack for reproducible notebook execution |
| `artifacts/.gitkeep` | Track empty artefacts directory |
| `backend/.gitkeep`, `frontend/.gitkeep` | Reserved application layers |
| `docs/.gitkeep` | Documentation root (this report supersedes placeholder-only state) |
| `experiments/.gitkeep`, `models/.gitkeep`, `scripts/.gitkeep`, `tests/.gitkeep` | Research/engineering layout |
| `notebooks/urls/01_dataset_study.ipynb` | URL Dataset Study (substantive content in this milestone) |
| `notebooks/urls/02_preprocessing.ipynb` … `05_model_training.ipynb` | Sequential pipeline placeholders |
| `notebooks/emails/01_dataset_study.ipynb` … `05_model_training.ipynb` | Email-modality pipeline placeholders |
| `.cursor/rules/*.mdc`, `.cursor/rules/project.md` | Research methodology, coding, ML, and git standards |
| `.gitignore` | Exclude datasets, models, venv, and generated binaries |
| `reports/dataset-study/*.png` | Dataset-study figures (local artefacts; typically gitignored) |
| `docs/Project_Report_v02.md` / `.pdf` | This milestone report |

## 4. Files Modified

| Path | Change |
|------|--------|
| `notebooks/urls/01_dataset_study.ipynb` | Expanded from placeholder to a 40-cell publication-oriented study (v1.1.0), including metadata, RQs, comparison table, visualisations, key findings, and Notebook 02 next steps |

## 5. Technical Implementation

### 5.1 Notebook architecture

The URL dataset study is organised into twenty numbered sections spanning research framing, configuration, modular helpers, dual-corpus loading, overview, comparative profiling, schema analysis, inspection, data-quality assessment, statistics, timestamps, strengths/limitations, observations, preprocessing recommendations, key findings, and next steps.

Helper functions centralise repeated logic for:

- corpus loading (`load_phishtank`, `load_tranco`);
- schema documentation and missingness;
- URL/domain validity heuristics;
- uniqueness and timestamp analysis;
- comparative profiling (`compare_url_corpora`);
- figure generation (missingness, dtypes, duplicates, class composition, length histograms, timelines).

### 5.2 Analytical method

- **Read-only I/O:** source CSVs are loaded into memory; no writes to `datasets/raw/`.
- **Evidence discipline:** quantitative claims are computed from the loaded frames.
- **Phase separation:** preprocessing, feature engineering, and training are explicitly excluded.
- **Path handling:** repository root discovery uses `pathlib` so the notebook runs from the repo root or `notebooks/urls/`.

### 5.3 Dependencies

`requirements.txt` pins pandas, numpy, matplotlib, scikit-learn, Jupyter, and related tooling to support reproducible execution of the URL pipeline notebooks.

## 6. Research Decisions

1. **Dual-corpus design:** PhishTank supplies verified phishing positives with timestamps; Tranco supplies a large benign-domain prior. This pairing matches the binary detection goal while acknowledging representation mismatch (URL vs domain).
2. **No preprocessing in Notebook 01:** preserves an immutable raw baseline for dissertation auditability.
3. **Adaptive-learning criterion:** chronological suitability is judged from PhishTank timestamp span and volume; Tranco is treated as a static prior because it lacks timestamps.
4. **Imbalance treated as design input, not a bug:** extreme raw row imbalance is documented and deferred to sampling strategy in preprocessing.
5. **Governance-first repository:** Cursor rules encode phase separation (Dataset Study → … → Documentation) before modelling work begins.

## 7. Challenges Encountered

1. Tranco ships without a header and stores domains rather than full URLs, complicating direct comparison with PhishTank.
2. Raw class composition is heavily skewed toward Tranco rows, risking naïve merge bias.
3. PhishTank contains duplicate URL strings that could leak across splits if ignored.
4. Large notebook outputs and figure generation required careful modularisation to remain maintainable and executable end-to-end.
5. PDF tooling was not initially present in the environment and had to be introduced for milestone documentation.

## 8. Solutions Implemented

1. Explicit column naming for Tranco (`rank`, `domain`) at load time, with a formal comparative profile table.
2. Documented sampling/alignment requirements for Notebook 02 rather than silently merging corpora.
3. Uniqueness reporting and duplicate visualisations for URL/domain keys.
4. Shared plotting/helpers API and automated notebook execution to validate top-to-bottom reproducibility.
5. ReportLab-based versioned PDF generation under `docs/`, preserving prior progress artefacts.

## 9. Screenshots / Diagrams

Figures generated by Notebook 01 (stored under `reports/dataset-study/`):

- `url_dataset_scale_comparison.png`
- `url_phishtank_missingness.png` / `url_tranco_missingness.png`
- `url_phishtank_dtypes.png` / `url_tranco_dtypes.png`
- `url_duplicate_summary.png`
- `url_implied_class_composition.png`
- `url_string_length_histograms.png`
- `url_phishtank_top_targets.png`
- `url_phishtank_monthly_submissions.png`

## 10. Next Development Tasks

1. Implement `notebooks/urls/02_preprocessing.ipynb`:
   - deduplicate PhishTank URLs;
   - parse/normalise UTC timestamps and categorical flags;
   - validate URL/domain strings;
   - define URL↔domain alignment policy for Tranco;
   - construct a leakage-aware, imbalance-aware modelling table under `datasets/processed/` while keeping `datasets/raw/` immutable;
   - record dataset version hashes.
2. Proceed to URL EDA (`03_eda.ipynb`) only after preprocessing completes.
3. Parallel track: begin email-modality dataset study when email raw corpora are finalised.
4. Continue versioned milestone reports under `docs/` after each completed phase.

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/Project_Progress_Report_v1.pdf` | Initial project progress snapshot |
| **v02** | `docs/Project_Report_v02.pdf` (this document) | URL Dataset Study complete; project scaffolding and dependency pin |

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten.*
"""


def build_pdf(md_text: str) -> None:
    sty = styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=f"Project Report {VERSION}",
        author="Banujan Ravishankar",
    )
    story: list = []

    story.append(Paragraph(TITLE, sty["CoverTitle"]))
    story.append(Paragraph(f"Project Report {VERSION}", sty["CoverSub"]))
    story.append(Paragraph(f"Milestone: {MILESTONE}", sty["CoverSub"]))
    story.append(Paragraph(f"Date: {REPORT_DATE} (UTC)", sty["CoverSub"]))
    story.append(Paragraph("Author: Banujan Ravishankar", sty["CoverSub"]))
    story.append(Paragraph("Branch: feature/url-pipeline", sty["CoverSub"]))
    story.append(Spacer(1, 0.25 * inch))

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This milestone completed a research-grade, read-only Dataset Study for the URL phishing "
            "detection pipeline. Notebook <font face='Courier'>01_dataset_study.ipynb</font> analyses "
            "PhishTank verified phishing URLs and the Tranco top-domain list without modifying source "
            "files, without feature engineering, and without model training. The study establishes "
            "dataset quality, comparative structure, temporal suitability for adaptive learning, and "
            "an explicit preprocessing agenda for Notebook 02. Supporting foundations include Cursor "
            "research/coding rules, a comprehensive <font face='Courier'>.gitignore</font>, repository "
            "scaffolding with <font face='Courier'>.gitkeep</font> placeholders, and a pinned "
            "<font face='Courier'>requirements.txt</font>.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Deliver a dissertation-suitable URL dataset study notebook with formal academic narrative.",
                "Profile PhishTank and Tranco using modular helper functions and computed statistics only.",
                "Complete schema, quality, statistical, and timestamp analyses with evidence-backed findings.",
                "Add research metadata, objectives, research questions, comparison table, key findings, and next steps.",
                "Generate reproducible figures under reports/dataset-study/.",
                "Establish project governance artefacts (rules, ignore rules, folder layout, dependency pin file).",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    added = [
        ["Path", "Purpose"],
        ["requirements.txt", "Pinned scientific/Jupyter stack"],
        ["notebooks/urls/01_dataset_study.ipynb", "URL Dataset Study (core deliverable)"],
        ["notebooks/urls|emails/02-05_*.ipynb", "Sequential pipeline placeholders"],
        ["*/.gitkeep (layout dirs)", "Track empty research directories"],
        [".cursor/rules/*", "Research, coding, ML, git standards"],
        [".gitignore", "Exclude datasets, models, secrets, venv"],
        ["docs/Project_Report_v02.*", "This milestone report"],
    ]
    t = Table(added, colWidths=[2.6 * inch, 3.6 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.Color(0.93, 0.95, 0.95)]),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 0.15 * inch))

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        Paragraph(
            "<b>notebooks/urls/01_dataset_study.ipynb</b> — expanded from a placeholder into a 40-cell "
            "publication-oriented study (version 1.1.0), adding metadata, research questions, a "
            "PhishTank–Tranco comparison table, visualisations, key findings, and Notebook 02 next steps.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(
        Paragraph(
            "<b>Notebook architecture.</b> Twenty numbered sections cover research framing, configuration, "
            "modular helpers, dual-corpus loading, overview, comparative profiling, schema analysis, "
            "inspection, quality assessment, statistics, timestamps, strengths/limitations, observations, "
            "preprocessing recommendations, key findings, and next steps. Helpers centralise loading, "
            "schema/missingness reporting, URL/domain validity checks, uniqueness and timestamp analysis, "
            "comparative profiling, and figure generation.",
            sty["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            "<b>Analytical method.</b> Source CSVs are opened read-only into memory; no writes occur under "
            "datasets/raw/. Claims are derived from computed statistics. Preprocessing, feature engineering, "
            "and training are excluded by design. Repository paths are resolved with pathlib for portable execution.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Pair PhishTank (verified phishing URLs + timestamps) with Tranco (benign-domain prior).",
                "Keep Notebook 01 strictly pre-preprocessing to preserve an immutable raw baseline.",
                "Judge adaptive-learning suitability primarily from PhishTank chronology; treat Tranco as static.",
                "Treat raw imbalance as an experimental-design input for Notebook 02 sampling.",
                "Encode phase separation in Cursor rules before modelling work begins.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Tranco lacks headers and stores domains rather than full URLs.",
                "Severe raw row imbalance toward Tranco risks naive merge bias.",
                "Duplicate PhishTank URLs threaten train/test leakage.",
                "Large notebook outputs required modular helpers for maintainability.",
                "PDF generation libraries were initially unavailable in the environment.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Assign explicit Tranco columns and publish a formal comparative profile table.",
                "Document sampling and URL↔domain alignment requirements for Notebook 02.",
                "Report and visualise duplicate URL/domain key checks.",
                "Validate end-to-end notebook execution; archive figures under reports/dataset-study/.",
                "Produce a versioned ReportLab PDF under docs/ without overwriting prior reports.",
            ],
            sty["BulletText"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Selected figures produced by the URL dataset study notebook are embedded below.",
            sty["BodyJust"],
        )
    )
    story.extend(
        maybe_image(
            "url_dataset_scale_comparison.png",
            "Figure 1. Dataset scale comparison (PhishTank vs Tranco row counts).",
            sty,
        )
    )
    story.extend(
        maybe_image(
            "url_implied_class_composition.png",
            "Figure 2. Implied raw corpus composition by row counts.",
            sty,
            width=4.5 * inch,
        )
    )
    story.extend(
        maybe_image(
            "url_duplicate_summary.png",
            "Figure 3. Duplicate summary across key uniqueness checks.",
            sty,
        )
    )
    story.extend(
        maybe_image(
            "url_phishtank_monthly_submissions.png",
            "Figure 4. PhishTank monthly submission timeline (adaptive-learning relevance).",
            sty,
        )
    )

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Implement notebooks/urls/02_preprocessing.ipynb (deduplicate, parse timestamps, normalise flags, validate strings, align URL/domain representations, sample for imbalance, write to datasets/processed/).",
                "Only then proceed to URL EDA (03_eda.ipynb).",
                "Begin email-modality dataset study when raw email corpora are ready.",
                "Continue versioned milestone documentation under docs/ after each phase.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    hist = [
        ["Version", "Location", "Milestone"],
        ["v01", "progress-report/Project_Progress_Report_v1.pdf", "Initial progress snapshot"],
        ["v02", "docs/Project_Report_v02.pdf", "URL Dataset Study complete"],
    ]
    ht = Table(hist, colWidths=[0.8 * inch, 3.0 * inch, 2.4 * inch])
    ht.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 2), (-1, 2), colors.Color(0.85, 0.92, 0.88)),
            ]
        )
    )
    story.append(ht)
    story.append(Spacer(1, 0.2 * inch))
    story.append(
        Paragraph(
            "<i>Previous reports are retained. This document does not overwrite v01.</i>",
            sty["Caption"],
        )
    )

    doc.build(story)


def main() -> None:
    md = build_markdown()
    OUT_MD.write_text(md, encoding="utf-8")
    build_pdf(md)
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
