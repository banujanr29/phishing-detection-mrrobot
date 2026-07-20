"""Generate docs/Project_Report_v03.md and .pdf — cumulative URL pipeline progress."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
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
FIG_STUDY = ROOT / "reports" / "dataset-study"
FIG_PRE = ROOT / "reports" / "preprocessing"
OUT_PDF = DOCS / "Project_Report_v03.pdf"
OUT_MD = DOCS / "Project_Report_v03.md"

DOCS.mkdir(parents=True, exist_ok=True)

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v03"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "Cumulative URL Pipeline Progress: Dataset Study + Preprocessing "
    "+ Feature Catalog + Master Dataset"
)

# Facts locked to current master export (Notebook 02, protocol-preserving revision)
MASTER_ROWS = "1,064,586"
MASTER_COLS = "9"
PHISH_ROWS = "65,210"
TRANCO_ROWS = "999,376"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"
RATIO = "15.326 : 1"
MASTER_VERSION = "url_master_v1.0.0"
GENERATED_UTC = "2026-07-20 09:30:43 UTC"


def styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=base["Title"],
            fontSize=17,
            leading=21,
            alignment=TA_CENTER,
            spaceAfter=10,
        )
    )
    base.add(
        ParagraphStyle(
            name="CoverSub",
            parent=base["Normal"],
            fontSize=10,
            leading=13,
            alignment=TA_CENTER,
            spaceAfter=5,
        )
    )
    base.add(
        ParagraphStyle(
            name="H1Custom",
            parent=base["Heading1"],
            fontSize=13,
            spaceBefore=12,
            spaceAfter=6,
            textColor=colors.HexColor("#1f3333"),
        )
    )
    base.add(
        ParagraphStyle(
            name="H2Custom",
            parent=base["Heading2"],
            fontSize=11,
            spaceBefore=8,
            spaceAfter=4,
            textColor=colors.HexColor("#2F4F4F"),
        )
    )
    base.add(
        ParagraphStyle(
            name="BodyJust",
            parent=base["Normal"],
            fontSize=9.5,
            leading=13,
            alignment=TA_JUSTIFY,
            spaceAfter=7,
        )
    )
    base.add(
        ParagraphStyle(
            name="BulletText",
            parent=base["Normal"],
            fontSize=9.5,
            leading=12,
        )
    )
    base.add(
        ParagraphStyle(
            name="Caption",
            parent=base["Normal"],
            fontSize=8.5,
            leading=11,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444444"),
            spaceAfter=10,
        )
    )
    base.add(
        ParagraphStyle(
            name="SmallCell",
            parent=base["Normal"],
            fontSize=7.5,
            leading=9.5,
        )
    )
    return base


def bullets(items: list[str], style) -> ListFlowable:
    return ListFlowable(
        [
            ListItem(
                Paragraph(i, style),
                leftIndent=12,
                bulletColor=colors.HexColor("#2F4F4F"),
            )
            for i in items
        ],
        bulletType="bullet",
        start="•",
    )


def styled_table(rows: list[list], col_widths: list[float]) -> Table:
    # Wrap long cells
    sty = styles()
    wrapped = []
    for r_i, row in enumerate(rows):
        wrapped_row = []
        for cell in row:
            if r_i == 0:
                wrapped_row.append(Paragraph(f"<b>{cell}</b>", sty["SmallCell"]))
            else:
                wrapped_row.append(Paragraph(str(cell), sty["SmallCell"]))
        wrapped.append(wrapped_row)
    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.whitesmoke, colors.Color(0.93, 0.95, 0.95)],
                ),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def maybe_image(path: Path, caption: str, sty, width=6.0 * inch) -> list:
    if not path.exists():
        return [Paragraph(f"<i>[Figure not found: {path.name}]</i>", sty["Caption"])]
    img = Image(str(path), width=width, height=width * 0.48)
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

This report consolidates **all URL-modality research progress to date** for the Adaptive Phishing Detection Framework, intended as a reusable chapter-level artefact for the final dissertation / project report.

Work completed spans four coherent deliverables:

1. **Project governance and scaffolding** — research methodology rules, coding/ML standards, repository layout, pinned dependencies, and `.gitignore` policies that keep raw/processed data out of version control while preserving reproducibility artefacts.
2. **Notebook 01 — Dataset Study** — a read-only, evidence-based characterisation of PhishTank (verified phishing URLs) and Tranco (benign domain prior), establishing quality findings, temporal suitability for adaptive learning, and an explicit preprocessing agenda.
3. **Notebook 02 — Data Preprocessing** — an auditable cleaning, schema-standardisation, merge, validation, and export pipeline that produces the **master URL dataset** (`url_master_v1.0.0`, {MASTER_ROWS} rows × {MASTER_COLS} columns).
4. **Research design documents** — a Feature Catalog (design only; no extraction) and a Master Dataset specification for downstream citation.

A critical methodological revision was applied after the first preprocessing export: **Tranco domains are stored without synthetic `http://` / `https://` schemes**, so that fabricated protocol information cannot bias later HTTPS-related features. PhishTank URLs remain unchanged. Temporary scheme injection is allowed only inside parser helpers and is never written back to disk.

**Current master snapshot:** version `{MASTER_VERSION}`; SHA-256 `{MASTER_SHA}`; generated {GENERATED_UTC}; phishing={PHISH_ROWS}, benign={TRANCO_ROWS}; class ratio ≈ {RATIO} (benign:phishing).

**Phase status:** Dataset Study and Data Preprocessing for the URL modality are complete. EDA, feature extraction, feature selection, and model training have **not** begun.

---

## 2. Objectives Completed

### 2.1 Project foundations

1. Encode phase separation (Dataset Study → Preprocessing → EDA → Feature Engineering → … → Documentation) in Cursor rules.
2. Pin a reproducible scientific Python stack in `requirements.txt`.
3. Establish clean directory layout (`datasets/`, `notebooks/`, `docs/`, `reports/`, `models/`, …).
4. Exclude large/sensitive artefacts via `.gitignore` while keeping notebook and documentation history.

### 2.2 Dataset Study (Notebook 01)

1. Deliver a dissertation-suitable URL dataset study notebook with research metadata, objectives, and research questions.
2. Profile PhishTank and Tranco with modular helpers and computed statistics only.
3. Assess completeness, duplicates, validity heuristics, and PhishTank temporal coverage for adaptive learning.
4. Publish comparative tables, key findings, preprocessing recommendations, and figures under `reports/dataset-study/`.

### 2.3 Preprocessing (Notebook 02)

1. Clean PhishTank and Tranco **independently** under documented policies.
2. Standardise to a common nine-column master schema without inventing Tranco protocols.
3. Merge, validate (duplicates, labels, identifier validity, schema), and export the master CSV with SHA-256.
4. Persist preprocessing statistics, decision log, and validation figures under `reports/preprocessing/`.
5. Document Protocol Handling and regenerate the master after the no-synthetic-scheme revision.

### 2.4 Research documentation

1. Author `docs/research/feature_catalog.md` (candidate/approved/rejected feature design inventory).
2. Author `docs/research/master_dataset.md` (dataset identity, schema, limitations, downstream use).
3. Produce versioned milestone reports under `docs/` without overwriting prior versions.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `requirements.txt` | Pinned scientific / Jupyter stack |
| `.cursor/rules/*.mdc`, `.cursor/rules/project.md` | Research methodology, coding, ML, git standards |
| `.gitignore` | Exclude datasets, models, venv, secrets |
| `notebooks/urls/01_dataset_study.ipynb` | URL Dataset Study (complete) |
| `notebooks/urls/02_preprocessing.ipynb` | URL Preprocessing (complete; protocol-preserving) |
| `notebooks/urls/03_eda.ipynb` … `05_model_training.ipynb` | Sequential placeholders |
| `notebooks/emails/01_…05_*.ipynb` | Email-modality placeholders |
| `docs/research/feature_catalog.md` | Feature design catalog (no extraction) |
| `docs/research/master_dataset.md` | Master dataset identity record |
| `datasets/processed/urls/url_dataset_processed.csv` | Master URL table (local; gitignored) |
| `reports/dataset-study/*.png` | Dataset-study figures |
| `reports/preprocessing/*.png|json|csv` | Preprocessing figures and statistics |
| `docs/Project_Report_v02.md` / `.pdf` | Prior milestone report (retained) |
| `docs/Project_Report_v03.md` / `.pdf` | This cumulative report |
| `scripts/generate_project_report_v02.py` | v02 PDF generator (retained) |
| `scripts/generate_project_report_v03.py` | v03 PDF generator |
| Various `*/.gitkeep` | Track empty research directories |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `notebooks/urls/01_dataset_study.ipynb` | Expanded to publication-oriented Dataset Study (v1.1.0) |
| `notebooks/urls/02_preprocessing.ipynb` | Implemented full preprocessing pipeline; revised Tranco protocol handling to preserve bare domains |
| `docs/research/master_dataset.md` | Refresh to match protocol-preserving master export (`{MASTER_VERSION}`) |
| `datasets/processed/urls/url_dataset_processed.csv` | Regenerated after protocol revision |
| `reports/preprocessing/*` | Regenerated statistics, decisions, and figures |

---

## 5. Technical Implementation

### 5.1 Research pipeline architecture

```text
datasets/raw/urls/phishtank.csv  ──►  01_dataset_study (read-only)
datasets/raw/urls/tranco.csv     ──►         │
                                             ▼
                                      02_preprocessing
                                             │
                                             ▼
                    datasets/processed/urls/url_dataset_processed.csv
                                             │
                    docs/research/feature_catalog.md (design only)
                    docs/research/master_dataset.md (identity)
                                             │
                                             ▼
                                      03_eda (next)
                                      04_feature_engineering
                                      05_model_training
```

Phase separation is enforced: no feature extraction or training occurs before EDA and catalog approval.

### 5.2 Notebook 01 — Dataset Study method

- **Read-only I/O** on raw CSVs; no writes under `datasets/raw/`.
- Modular helpers for loading, schema, missingness, uniqueness, timestamps, comparison, and plotting.
- Evidence discipline: quantitative claims computed from loaded frames.
- Adaptive-learning suitability assessed from PhishTank chronological span and volume; Tranco treated as a static benign prior.

### 5.3 Notebook 02 — Preprocessing pipeline

Independent cleaning policies:

| Corpus | Key actions |
|--------|-------------|
| PhishTank | Drop missing/invalid URLs; parse UTC timestamps; deduplicate URLs (keep most recent verification); drop `phish_id` / `phish_detail_url`; keep adaptive metadata; `label=1`, `source=PhishTank` |
| Tranco | Drop missing/invalid domains; lowercase/strip; deduplicate by domain (keep lowest rank); keep `domain`/`rank`; `label=0`, `source=Tranco`; timestamps = `NaT` |

**Master schema (order preserved):**  
`url`, `label`, `source`, `submission_time`, `verification_time`, `target`, `verified`, `online`, `rank`

**Protocol Handling (revision):** Tranco domains are stored **as bare domains** in `url` (e.g. `google.com`). No synthetic scheme is prepended. Helper `ensure_scheme_for_parsing()` may temporarily add a scheme for parsers such as `urlparse` but must not mutate the stored dataset. Validation accepts either a valid HTTP(S) URL (PhishTank) or a valid domain (Tranco) via `is_valid_master_url_field()`.

**Merge policy:** exact identifier collisions across sources prefer PhishTank (verified phishing evidence). After the protocol revision, this build recorded **0** such collisions.

**Export & audit:** CSV written to `datasets/processed/urls/url_dataset_processed.csv` with SHA-256, plus JSON/CSV statistics and a decision log (D01–D12).

### 5.4 Quantitative cleaning outcomes (current build)

| Metric | Value |
|--------|------:|
| PhishTank input → output | 65,213 → 65,210 (3 duplicate URLs removed) |
| Tranco input → output | 1,000,000 → 999,376 (624 invalid domains removed) |
| Master rows × columns | {MASTER_ROWS} × {MASTER_COLS} |
| Label 1 (phishing) | {PHISH_ROWS} |
| Label 0 (benign) | {TRANCO_ROWS} |
| Benign:phishing ratio | ≈ {RATIO} |
| Validation | Passed (0 duplicate identifiers, 0 missing labels, 0 invalid identifiers) |
| Master SHA-256 | `{MASTER_SHA}` |

### 5.5 Feature Catalog (design only)

`docs/research/feature_catalog.md` classifies candidate handcrafted features into Lexical, Domain, Path, Keyword, Statistical, Host/Content (external), and Metadata categories. Each entry records name, category, description, motivation, source (`UCI Inspired` / `Literature` / `Proposed`), and status (`Candidate` / `Approved` / `Rejected`).

Initial inventory: **40 Candidate**, **0 Approved**, **9 Rejected** (external/host/content features requiring live network or HTML inspection — deferred for offline reproducibility). UCI is inspiration only; it is **not** used as training data.

### 5.6 Algorithms and helpers (implementation detail)

- URL validity: `urllib.parse.urlparse` requiring `http`/`https` + non-empty host (PhishTank).
- Domain validity: ASCII DNS label regex (Tranco).
- Deduplication: stable mergesort ordering; PhishTank keeps latest `verification_time`; Tranco keeps lowest `rank`.
- Timestamp parsing: `pandas.to_datetime(..., utc=True, errors="coerce")`.
- Flag normalisation: yes/no → nullable boolean.
- Integrity: SHA-256 digests of raw and processed files for dissertation audit trails.
- Logging preferred over informal printing throughout notebooks.

---

## 6. Research Decisions

1. **Dual-corpus supervision:** PhishTank = phishing positives with timestamps; Tranco = large benign-domain prior.
2. **Immutable raw archive:** all mutations occur only in processed outputs.
3. **Independent cleaning before merge:** avoids obscuring source-specific failure modes.
4. **No synthetic Tranco protocol:** preserves source fidelity; HTTPS/HTTP is not a reliable cross-source predictive signal.
5. **UCI excluded from training:** used only to inspire handcrafted feature ideas.
6. **Metadata retention for adaptive learning:** keep timestamps, verification flags, brand targets, and Tranco rank even when currently homogeneous or sparse.
7. **No balancing in preprocessing:** extreme imbalance is archived honestly; sampling belongs to EDA/modelling design.
8. **Feature design before extraction:** catalog statuses must be reviewed before Notebook 04 implements features.
9. **Collision policy:** prefer PhishTank on exact identifier collisions so verified phishing is never labelled benign.
10. **Versioned documentation:** milestone reports accumulate; prior PDFs are never overwritten.

---

## 7. Challenges Encountered

1. Tranco provides domains without headers or timestamps, while PhishTank provides full URLs with chronology — representation mismatch.
2. Extreme raw/processed class imbalance (~15:1) risks naïve modelling bias.
3. PhishTank duplicate URLs threaten leakage across chronological or random splits.
4. First preprocessing draft invented `http://{{domain}}/` for schema uniformity, risking **protocol feature bias**.
5. Exact cross-source collisions under the synthetic-scheme design required a prefer-PhishTank resolution rule.
6. Master CSV round-trips may coerce dtypes (timestamps as strings; nullable rank as float) — downstream notebooks must re-parse types.
7. Large corpora (~1M Tranco rows) require efficient pandas pipelines and long notebook execution timeouts.
8. Keeping dissertation documentation synchronised with evolving preprocessing decisions (catalog + master identity + milestone PDFs).

---

## 8. Solutions Implemented

1. Explicit Tranco load schema (`rank`, `domain`) and formal comparative profiling in Notebook 01.
2. Documented imbalance as an experimental-design input rather than silently downsampling in preprocessing.
3. URL deduplication with most-recent-verification retention; uniqueness validation on the master table.
4. Protocol Handling revision: store bare Tranco domains; add `ensure_scheme_for_parsing` for ephemeral parser use only; regenerate master CSV and audit hashes.
5. Prefer-PhishTank collision resolution with logged counts (0 collisions after protocol revision).
6. Master Dataset specification documenting dtype reload caveats and intended downstream use.
7. Modular helpers, logging, pathlib configuration, automated `nbconvert` execution for reproducibility.
8. Versioned ReportLab PDF + Markdown reports under `docs/` (v02 retained; v03 cumulative).

---

## 9. Screenshots / Diagrams

### Dataset Study (`reports/dataset-study/`)

- `url_dataset_scale_comparison.png`
- `url_implied_class_composition.png`
- `url_duplicate_summary.png`
- `url_phishtank_monthly_submissions.png`
- `url_phishtank_missingness.png` / `url_tranco_missingness.png`
- `url_phishtank_dtypes.png` / `url_tranco_dtypes.png`
- `url_string_length_histograms.png`
- `url_phishtank_top_targets.png`

### Preprocessing (`reports/preprocessing/`)

- `url_preprocessing_funnel.png`
- `url_master_label_composition.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. **Refresh citation docs if needed** — ensure any external drafts cite `{MASTER_VERSION}` and SHA-256 `{MASTER_SHA[:16]}…`.
2. **Review Feature Catalog** — promote a minimal Approved subset (prefer offline lexical/path/keyword features); keep Rejected host/content features deferred.
3. **Implement `notebooks/urls/03_eda.ipynb`** on `url_dataset_processed.csv`:
   - class imbalance characterisation;
   - lexical contrasts by source/label;
   - PhishTank temporal structure;
   - implications of bare-domain benign rows for scheme-based analyses.
4. **Design sampling / leakage controls** for modelling (stratification, chronological splits, benign pairing rules for adaptive learning).
5. **Feature engineering (`04_feature_engineering.ipynb`)** — extract only Approved catalog features; use `ensure_scheme_for_parsing` where parsers require a scheme; never invent stored protocols.
6. **Baseline modelling (`05_model_training.ipynb`)** only after feature analysis and selection.
7. **Email modality** — begin `notebooks/emails/01_dataset_study.ipynb` when email corpora are ready.
8. Continue versioned milestone reports after each completed phase.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/Project_Progress_Report_v1.pdf` | Initial project progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | URL Dataset Study complete; scaffolding & dependencies |
| **v03** | `docs/Project_Report_v03.pdf` (this document) | Cumulative: Dataset Study + Preprocessing (protocol-preserving) + Feature Catalog + Master Dataset |

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. This document is suitable for inclusion or adaptation in the final dissertation methodology / progress chapters.*
"""


def build_pdf() -> None:
    sty = styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"Project Report {VERSION}",
        author="Banujan Ravishankar",
    )
    story: list = []

    story.append(Paragraph(TITLE, sty["CoverTitle"]))
    story.append(Paragraph(f"Project Report {VERSION}", sty["CoverSub"]))
    story.append(
        Paragraph(
            "Cumulative URL Pipeline Progress: Dataset Study, Preprocessing, "
            "Feature Catalog & Master Dataset",
            sty["CoverSub"],
        )
    )
    story.append(Paragraph(f"Date: {REPORT_DATE} (UTC)", sty["CoverSub"]))
    story.append(Paragraph("Author: Banujan Ravishankar", sty["CoverSub"]))
    story.append(Paragraph("Branch: feature/url-pipeline", sty["CoverSub"]))
    story.append(Spacer(1, 0.18 * inch))

    # 1
    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This report consolidates all URL-modality research progress to date for the Adaptive "
            "Phishing Detection Framework. Completed work includes project governance/scaffolding, "
            "a read-only Dataset Study (Notebook 01), a full Data Preprocessing pipeline (Notebook 02) "
            f"producing master dataset <font face='Courier'>{MASTER_VERSION}</font> "
            f"({MASTER_ROWS} rows × {MASTER_COLS} columns), a Feature Catalog design document, and a "
            "Master Dataset specification. A methodological revision ensures Tranco domains are stored "
            "without synthetic HTTP/HTTPS schemes, preventing fabricated protocol bias in later features. "
            "EDA, feature extraction, and model training have not yet begun.",
            sty["BodyJust"],
        )
    )

    # 2
    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Establish research rules, pinned dependencies, repository layout, and .gitignore policy.",
                "Complete Notebook 01 Dataset Study with RQs, quality analysis, temporal assessment, and figures.",
                "Complete Notebook 02 Preprocessing: independent cleaning, schema alignment, merge, validation, export.",
                "Revise Tranco protocol handling to preserve bare domains; regenerate master CSV with SHA-256.",
                "Publish Feature Catalog (design only) and Master Dataset identity documentation.",
                "Produce versioned milestone reports under docs/ without overwriting prior versions.",
            ],
            sty["BulletText"],
        )
    )

    # 3
    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["notebooks/urls/01_dataset_study.ipynb", "URL Dataset Study (complete)"],
                ["notebooks/urls/02_preprocessing.ipynb", "URL Preprocessing (complete)"],
                ["docs/research/feature_catalog.md", "Feature design catalog"],
                ["docs/research/master_dataset.md", "Master dataset identity record"],
                ["datasets/processed/urls/url_dataset_processed.csv", "Master URL table (gitignored)"],
                ["reports/dataset-study|preprocessing/*", "Figures and preprocessing statistics"],
                ["docs/Project_Report_v02|v03.*", "Versioned milestone reports"],
                ["requirements.txt + .cursor/rules/*", "Reproducibility & research governance"],
            ],
            [2.7 * inch, 3.7 * inch],
        )
    )
    story.append(Spacer(1, 0.1 * inch))

    # 4
    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Change"],
                [
                    "01_dataset_study.ipynb",
                    "Expanded to publication-oriented study v1.1.0",
                ],
                [
                    "02_preprocessing.ipynb",
                    "Full pipeline + protocol-preserving Tranco revision",
                ],
                [
                    "master_dataset.md / processed CSV / reports",
                    "Aligned to current master export and hashes",
                ],
            ],
            [2.4 * inch, 4.0 * inch],
        )
    )

    story.append(PageBreak())

    # 5
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(Paragraph("5.1 Pipeline architecture", sty["H2Custom"]))
    story.append(
        Paragraph(
            "Raw PhishTank and Tranco corpora are studied read-only in Notebook 01, then cleaned "
            "independently and merged in Notebook 02 into "
            "<font face='Courier'>datasets/processed/urls/url_dataset_processed.csv</font>. "
            "Feature design is captured in <font face='Courier'>feature_catalog.md</font> without "
            "extraction. Downstream EDA and modelling consume the master CSV only.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5.2 Preprocessing method", sty["H2Custom"]))
    story.append(
        Paragraph(
            "PhishTank cleaning removes missing/invalid URLs, parses UTC timestamps, deduplicates by URL "
            "(retain most recent verification), drops UI identifiers, and assigns label=1. Tranco cleaning "
            "validates domains, deduplicates by domain (retain lowest rank), assigns label=0, and leaves "
            "timestamps as NaT. The shared schema has nine columns. Protocol Handling stores Tranco domains "
            "verbatim in the url column; <font face='Courier'>ensure_scheme_for_parsing</font> may prepend "
            "a temporary scheme only inside parsers.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5.3 Current master statistics", sty["H2Custom"]))
    story.append(
        styled_table(
            [
                ["Metric", "Value"],
                ["Dataset version", MASTER_VERSION],
                ["Rows × columns", f"{MASTER_ROWS} × {MASTER_COLS}"],
                ["Phishing (label=1)", PHISH_ROWS],
                ["Benign (label=0)", TRANCO_ROWS],
                ["Benign:phishing ratio", RATIO],
                ["Generated (UTC)", GENERATED_UTC],
                ["SHA-256 (prefix)", MASTER_SHA[:32] + "…"],
                ["Validation", "All checks passed"],
            ],
            [2.2 * inch, 4.2 * inch],
        )
    )
    story.append(Spacer(1, 0.08 * inch))

    story.append(Paragraph("5.4 Feature Catalog", sty["H2Custom"]))
    story.append(
        Paragraph(
            "The catalog inventories lexical, domain, path, keyword, statistical, metadata, and "
            "external host/content features. Status codes are Candidate / Approved / Rejected. "
            "Initial counts: 40 Candidate, 0 Approved, 9 Rejected (external dependencies). "
            "UCI attributes inspire design only and are excluded from training data.",
            sty["BodyJust"],
        )
    )

    # 6
    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Pair PhishTank positives (timestamped) with Tranco benign domains.",
                "Never mutate datasets/raw/; write only to datasets/processed/.",
                "Clean corpora independently before schema merge.",
                "Do not invent HTTP/HTTPS for Tranco; protocol is not a reliable cross-source signal.",
                "Exclude UCI from the training table; use it only for feature inspiration.",
                "Retain adaptive-learning metadata (timestamps, flags, targets, ranks).",
                "Defer class balancing to EDA/modelling with explicit justification.",
                "Approve catalog features before implementing extraction.",
            ],
            sty["BulletText"],
        )
    )

    # 7
    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "URL vs domain representation mismatch between PhishTank and Tranco.",
                "Extreme class imbalance (~15:1) after merge.",
                "Duplicate phishing URLs risking leakage.",
                "Synthetic scheme draft risked HTTPS feature bias — corrected by protocol revision.",
                "CSV dtype round-trip issues for timestamps and nullable ranks.",
                "Scale (~1M Tranco rows) requiring efficient, reproducible notebook execution.",
            ],
            sty["BulletText"],
        )
    )

    # 8
    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Comparative profiling and explicit Tranco column naming in Notebook 01.",
                "Independent cleaning policies + decision log (D01–D12) in Notebook 02.",
                "Protocol-preserving storage of bare Tranco domains; ephemeral parse helper only.",
                "Prefer-PhishTank exact-collision rule; uniqueness validation on export.",
                "SHA-256 audit trail and master_dataset.md identity record.",
                "Versioned milestone PDFs (v02 retained; v03 cumulative).",
            ],
            sty["BulletText"],
        )
    )

    story.append(PageBreak())

    # 9
    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Selected figures from the Dataset Study and Preprocessing phases are embedded below.",
            sty["BodyJust"],
        )
    )
    story.extend(
        maybe_image(
            FIG_STUDY / "url_dataset_scale_comparison.png",
            "Figure 1. Dataset Study — scale comparison (PhishTank vs Tranco).",
            sty,
        )
    )
    story.extend(
        maybe_image(
            FIG_STUDY / "url_implied_class_composition.png",
            "Figure 2. Dataset Study — implied raw composition by row counts.",
            sty,
            width=4.4 * inch,
        )
    )
    story.extend(
        maybe_image(
            FIG_STUDY / "url_phishtank_monthly_submissions.png",
            "Figure 3. Dataset Study — PhishTank monthly submissions (adaptive-learning relevance).",
            sty,
        )
    )
    story.extend(
        maybe_image(
            FIG_PRE / "url_preprocessing_funnel.png",
            "Figure 4. Preprocessing — input/output row funnel by corpus.",
            sty,
        )
    )
    story.extend(
        maybe_image(
            FIG_PRE / "url_master_label_composition.png",
            "Figure 5. Preprocessing — master dataset composition by source and label.",
            sty,
            width=4.6 * inch,
        )
    )

    # 10
    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Review Feature Catalog and mark a minimal Approved feature set.",
                "Implement notebooks/urls/03_eda.ipynb on the master CSV (imbalance, lexicon, temporality, bare-domain implications).",
                "Design sampling and chronological/leakage controls before modelling.",
                "Implement 04_feature_engineering.ipynb for Approved features only.",
                "Baseline modelling in 05_model_training.ipynb after feature selection.",
                "Begin email-modality dataset study when corpora are ready.",
                "Continue versioned reports after each completed phase.",
            ],
            sty["BulletText"],
        )
    )

    # 11
    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Location", "Milestone"],
                ["v01", "progress-report/Project_Progress_Report_v1.pdf", "Initial progress snapshot"],
                ["v02", "docs/Project_Report_v02.pdf", "URL Dataset Study complete"],
                [
                    "v03",
                    "docs/Project_Report_v03.pdf (this document)",
                    "Cumulative URL study + preprocessing + catalog + master dataset",
                ],
            ],
            [0.7 * inch, 2.8 * inch, 2.9 * inch],
        )
    )
    story.append(Spacer(1, 0.15 * inch))
    story.append(
        Paragraph(
            "<i>Previous reports are retained and not overwritten. This document is suitable for "
            "adaptation into the final dissertation methodology and progress chapters.</i>",
            sty["Caption"],
        )
    )

    doc.build(story)


def main() -> None:
    md = build_markdown()
    OUT_MD.write_text(md, encoding="utf-8")
    build_pdf()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
