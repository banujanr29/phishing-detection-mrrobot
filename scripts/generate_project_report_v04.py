"""Generate docs/Project_Report_v04.md and .pdf — EDA + Feature Catalog v2 + FE Design."""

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
FIG_EDA = ROOT / "reports" / "eda"
FIG_V04 = DOCS / "report-figures" / "v04"
OUT_PDF = DOCS / "Project_Report_v04.pdf"
OUT_MD = DOCS / "Project_Report_v04.md"

DOCS.mkdir(parents=True, exist_ok=True)

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v04"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "Exploratory Data Analysis + Feature Catalog v2 Freeze "
    "+ Feature Engineering Design Blueprint"
)

MASTER_ROWS = "1,064,586"
PHISH_ROWS = "65,210"
TRANCO_ROWS = "999,376"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"
RATIO = "15.326 : 1"
MASTER_VERSION = "url_master_v1.0.0"
EDA_GENERATED = "2026-07-20 10:20:58 UTC"
CATALOG_VERSION = "2.0.0"
APPROVED = "18"
EVALUATE = "20"
REJECTED = "14"
PLOT_SAMPLE = "15,000"
MWU_MAX = "50,000"
SEED = "42"


def styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=base["Title"],
            fontSize=16,
            leading=20,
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


def maybe_image(path: Path, caption: str, sty, width=6.1 * inch, aspect=0.55) -> list:
    if not path.exists():
        return [Paragraph(f"<i>[Figure not found: {path.name}]</i>", sty["Caption"])]
    img = Image(str(path), width=width, height=width * aspect)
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

This milestone freezes the empirical and architectural foundation required before Feature Engineering begins.

Work completed since Project Report v03:

1. **Notebook 03 — Exploratory Data Analysis (EDA)** on the protocol-preserving master dataset (`{MASTER_VERSION}`), answering RQ1–RQ10 with full-data statistics, controlled plot sampling (n={PLOT_SAMPLE}, seed={SEED}), Mann–Whitney U + Cliff’s δ, and χ² + Cramer’s V where appropriate.
2. **Feature Catalog v2 (`{CATALOG_VERSION}`)** — official feature freeze translating EDA evidence into **{APPROVED} Approved**, **{EVALUATE} Evaluate Later**, and **{REJECTED} Rejected** decisions.
3. **Feature Engineering Design Specification** — Notebook 04 software architecture and process blueprint (no extraction yet), refined for maintainability: primary extractors exclude Path (zero Approved path features), identity vs model columns, metadata handling, matrix versioning, quality verification, backend compatibility, naming standards, and Project Freeze Status.

**Master identity unchanged:** rows={MASTER_ROWS}; phishing={PHISH_ROWS}; benign={TRANCO_ROWS}; ratio ≈ {RATIO}; SHA-256 `{MASTER_SHA}`.

**Phase status:** Dataset Study, Preprocessing, EDA, Feature Catalog v2, and FE Design are **Frozen**. Notebook 04 Feature Engineering is **Pending Implementation**. No new features may be introduced without updating Feature Catalog v2.

---

## 2. Objectives Completed

### 2.1 Exploratory Data Analysis (Notebook 03)

1. Characterise class imbalance and source–label structure on the full master table.
2. Quantify lexical and structural contrasts (length, dots, digits, hyphens, underscores, symbols, IP literals).
3. Measure phishing keyword presence rates and aggregate hit intensity.
4. Assess statistical candidates (entropy; ratios deferred/approved per Catalog v2).
5. Profile PhishTank chronology, brand targets, and Tranco rank distribution for adaptive-learning protocols.
6. Produce candidate evidence (RQ8), bias/limitation register (RQ9), and FE recommendations (RQ10).
7. Export reproducible artefacts under `reports/eda/` without modifying the master CSV.

### 2.2 Feature Catalog v2 Freeze

1. Replace Catalog v1 candidate inventory with binding ✅ / ⚠ / ❌ decisions grounded in EDA.
2. Approve a minimal, offline, interpretable first-pass set of **{APPROVED}** features.
3. Defer path/TLD/experimental items that are promising but confounded or under-specified.
4. Reject HTTPS-as-feature, live WHOIS/DNS/HTML, and raw metadata predictors.
5. Record Project Freeze Status so Notebook 04 cannot invent features.

### 2.3 Feature Engineering Design Blueprint

1. Specify Notebook 04 inputs, outputs, constraints, and high-level architecture.
2. Define modular extractors aligned to Approved categories (Lexical, Domain, Keyword, Statistical).
3. Reserve `PathFeatureExtractor` under Future Extension Modules (not implemented in Notebook 04).
4. Separate Identity Columns from Model Feature Columns; forbid identity leakage.
5. Document metadata handling, feature-matrix versioning (`url_features_v1/v2/v3.csv`), quality verification, naming standards, SE requirements, backend single/batch/streaming compatibility, and Notebook 05 preparation pipeline.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/urls/03_eda.ipynb` | Full EDA notebook (executed; frozen) |
| `reports/eda/*.png` | RQ1–RQ7 visualisation figures |
| `reports/eda/eda_summary.json` | EDA run identity and artefact index |
| `reports/eda/rq8_candidate_evidence.csv` | Candidate-level statistical evidence |
| `reports/eda/rq9_biases_limitations.csv` | Bias and limitation register |
| `reports/eda/rq10_fe_recommendations.csv` | Approve / Evaluate / Reject recommendations |
| `docs/research/feature_catalog_v2.md` | Official feature freeze (`{CATALOG_VERSION}`) |
| `docs/research/feature_engineering_design.md` | Notebook 04 architecture blueprint |
| `docs/report-figures/v04/*.png` | Milestone diagrams for this report |
| `docs/Project_Report_v04.md` / `.pdf` | This milestone report |
| `scripts/generate_project_report_v04_figures.py` | Diagram generator |
| `scripts/generate_project_report_v04.py` | Markdown + PDF report generator |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `docs/research/feature_catalog_v2.md` | Added Project Freeze Status (Notebook 03 / Catalog / FE Design frozen; Notebook 04 pending) |
| `docs/research/feature_engineering_design.md` | Architecture refinements: Path extractor deferred; identity vs model columns; metadata; versioning; quality gates; naming; SE requirements; Notebook 05 pipeline; freeze status |
| `notebooks/urls/03_eda.ipynb` | Completed and executed EDA (frozen artefact; not further edited in this documentation pass) |

Prior reports (`Project_Report_v02`, `v03`) and Catalog v1 (`feature_catalog.md`) are retained unchanged.

---

## 5. Technical Implementation

### 5.1 Research pipeline (current)

```text
Master CSV (url_master_v1.0.0)
        ↓
03_eda.ipynb  →  reports/eda/*
        ↓
Feature Catalog v2 (freeze)  +  Feature Engineering Design
        ↓
04_feature_engineering.ipynb  (PENDING)
        ↓
url_features_v1.csv
        ↓
Feature Analysis & Selection → Baseline models → Adaptive learning
```

### 5.2 Notebook 03 — EDA method

| Control | Setting |
|---------|---------|
| Master SHA verified | `{MASTER_SHA}` |
| Full-data statistics | All {MASTER_ROWS} rows |
| Plot sample | n={PLOT_SAMPLE}, seed={SEED} |
| MWU subsample cap | ≤ {MWU_MAX} per class |
| Generated (UTC) | {EDA_GENERATED} |
| Notebook version | 1.0.0 |

Research questions covered RQ1 (source/label), RQ2 (imbalance), RQ3 (URL length), RQ4 (structural lexical), RQ5 (keywords), RQ6 (entropy), RQ7 (temporal/metadata), RQ8 (candidate evidence), RQ9 (biases), RQ10 (FE recommendations).

### 5.3 Feature Catalog v2 — Approved first pass ({APPROVED} features)

**Lexical (7):** `url_length`, `num_dots`, `num_digits`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`  
**Domain (1):** `domain_length`  
**Keywords (8):** `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`, `keyword_hit_count`  
**Statistical (2):** `digit_ratio`, `alpha_ratio`  
**Path Approved:** 0 (all path features Evaluate Later)

### 5.4 Feature Engineering Design — architecture highlights

Primary `FeatureExtractor` modules:

- `LexicalFeatureExtractor`
- `DomainFeatureExtractor`
- `KeywordFeatureExtractor`
- `StatisticalFeatureExtractor`

`PathFeatureExtractor` is documented only under **Future Extension Modules** because Catalog v2 approves zero path features. Notebook 04 must not implement it.

Expected first matrix: ≈ {MASTER_ROWS} × 21 (3 identity + {APPROVED} model features). Identity columns (`url`, `label`, `source`) are for audit/joins/traceability and must never be used as predictive inputs. Protocol metadata may be retained in an audit dataset for adaptive-learning protocols.

Quality gate before export:

```text
Feature Extraction → Feature Validation → Feature Statistics
→ Distribution Verification → Export
```

Every engineered feature must record min, max, mean, std, missing, unique counts, and dtype.

### 5.5 Algorithms and statistical tools (EDA)

- Mann–Whitney U with Cliff’s δ for continuous/count contrasts.
- χ² and Cramer’s V for keyword / categorical presence rates.
- Shannon entropy exploratory analysis for URL strings.
- Temporary scheme injection only inside parsers for bare Tranco domains (never written as protocol features).

---

## 6. Research Decisions

1. **Freeze before extract:** Catalog v2 decisions are binding for Notebook 04.
2. **Reject HTTPS feature:** bare Tranco domains make protocol non-comparable across classes.
3. **Defer all path features:** strong raw separation is confounded by URL-vs-domain representation.
4. **Approve core lexical + keyword + ratios first:** offline, cheap, interpretable baseline.
5. **Reject live WHOIS/DNS/HTML:** violates offline reproducibility.
6. **Reject raw metadata predictors:** leakage / construct-validity risks; keep fields for protocols.
7. **Identity ≠ features:** `url`/`source` never enter models; `label` is target only.
8. **Omit empty Path extractor from primary tree:** avoids implying path features are in scope.
9. **Version feature matrices:** `url_features_v1.csv` then v2/v3 for reproducibility.
10. **Evaluate usefulness before modelling:** Notebook 05 must run correlation / MI / importance / selection before baselines.

---

## 7. Challenges Encountered

1. Representation confounding: phishing rows are full URLs; benign rows are bare domains — path/query signals inflate class separation artificially.
2. Extreme imbalance (~{RATIO}) complicates plot readability and naive accuracy interpretation.
3. HTTPS and other protocol cues cannot be measured fairly after the protocol-preserving preprocessing revision.
4. Catalog v1 listed many Candidates; promoting without EDA would have produced an overfitted feature wishlist.
5. Early FE architecture included `PathFeatureExtractor` despite zero Approved path features — risk of scope creep.
6. Need to keep identity, protocol metadata, and model features conceptually separated for dissertation auditability.
7. Large master scale (~1.06M rows) requires sampled plots but full-data summary statistics for claims.
8. Documentation must freeze without rewriting EDA evidence or changing Approved/Evaluate/Rejected lists.

---

## 8. Solutions Implemented

1. Explicit RQ9 bias register documenting URL-vs-domain and protocol limitations.
2. Imbalance-aware reporting and controlled MWU/plot sampling with fixed seed.
3. Catalog Reject decision for `is_https` with justification tied to master protocol policy.
4. EDA-driven Catalog v2 with {APPROVED}/{EVALUATE}/{REJECTED} totals and Priority 1–4 Approved set.
5. Architecture revision: Path module moved to Future Extension Modules only.
6. Design sections for Identity vs Model columns, Metadata Handling, and matrix versioning.
7. EDA performance controls (`PLOT_SAMPLE_N`, `MWU_MAX_PER_CLASS`) documented in `eda_summary.json`.
8. Surgical refinements to frozen docs plus Project Freeze Status on both Catalog v2 and FE Design.

---

## 9. Screenshots / Diagrams

### Milestone diagrams (`docs/report-figures/v04/`)

- `v04_pipeline_freeze_status.png`
- `v04_catalog_decision_counts.png`
- `v04_extractor_architecture.png`
- `v04_feature_matrix_layout.png`
- `v04_quality_and_selection_pipelines.png`

### EDA figures (`reports/eda/`)

- `rq1_source_label_distribution.png`
- `rq2_class_imbalance.png`
- `rq3_url_length_*.png`
- `rq4_structural_boxplots.png`
- `rq5_keyword_rates.png`
- `rq6_url_entropy_*.png`
- `rq7_submission_timeline.png`, `rq7_top_targets.png`, `rq7_tranco_rank_hist.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. **Implement `notebooks/urls/04_feature_engineering.ipynb`** strictly per Catalog v2 Approved set and FE Design.
2. Export `datasets/processed/urls/url_features_v1.csv` with validation report, feature statistics, and extraction summary.
3. Support single-URL and batch extraction APIs in extractor modules (batch used now; single/streaming later).
4. **Notebook 05 preparation:** quality verification → correlation → redundancy → mutual information → model-based importance → feature selection → final training dataset.
5. Only then proceed to baseline model training with imbalance-aware metrics.
6. Promote Evaluate Later features only via Catalog v2.x revision with evidence.
7. Continue versioned milestone reports after Feature Engineering completes.
8. Email modality remains deferred until URL FE/modelling baselines exist.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/Project_Progress_Report_v1.pdf` | Initial project progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | URL Dataset Study complete; scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Dataset Study + Preprocessing + Catalog v1 + Master Dataset |
| **v04** | `docs/Project_Report_v04.pdf` (this document) | EDA + Feature Catalog v2 + Feature Engineering Design freeze |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v04/`

EDA PNGs used as evidence visuals remain under `reports/eda/` and are not overwritten.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / progress chapters.*
"""


def build_pdf() -> None:
    sty = styles()
    story: list = []

    story.append(Paragraph(TITLE, sty["CoverTitle"]))
    story.append(Paragraph(f"Project Report {VERSION}", sty["CoverSub"]))
    story.append(Paragraph(MILESTONE, sty["CoverSub"]))
    story.append(Paragraph(f"Date: {REPORT_DATE} (UTC) &nbsp;|&nbsp; Branch: feature/url-pipeline", sty["CoverSub"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(
        Paragraph(
            f"Master: {MASTER_VERSION} &nbsp;|&nbsp; Rows: {MASTER_ROWS} &nbsp;|&nbsp; "
            f"Catalog v2: {APPROVED} Approved / {EVALUATE} Evaluate / {REJECTED} Rejected",
            sty["CoverSub"],
        )
    )
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This milestone freezes the empirical and architectural foundation required before "
            "Feature Engineering. Notebook 03 EDA answered RQ1–RQ10 on the protocol-preserving "
            f"master dataset; Feature Catalog v2 ({CATALOG_VERSION}) translated evidence into "
            f"{APPROVED} Approved, {EVALUATE} Evaluate Later, and {REJECTED} Rejected decisions; "
            "and the Feature Engineering Design document provides the Notebook 04 blueprint "
            "(no extraction yet). Notebooks 01–03, Catalog v2, and FE Design are Frozen; "
            "Notebook 04 remains Pending Implementation.",
            sty["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            f"Master SHA-256 <font face='Courier' size='8'>{MASTER_SHA}</font>; "
            f"class ratio ≈ {RATIO} (benign:phishing).",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(Paragraph("2.1 Exploratory Data Analysis", sty["H2Custom"]))
    story.append(
        bullets(
            [
                "Full-data imbalance and source–label characterisation (RQ1–RQ2).",
                "Lexical/structural contrasts with MWU and Cliff’s δ (RQ3–RQ4).",
                "Keyword rates with χ² / Cramer’s V; entropy exploration (RQ5–RQ6).",
                "Temporal and metadata profiling for adaptive protocols (RQ7).",
                "Candidate evidence, bias register, and FE recommendations (RQ8–RQ10).",
            ],
            sty["BulletText"],
        )
    )
    story.append(Paragraph("2.2 Feature Catalog v2", sty["H2Custom"]))
    story.append(
        bullets(
            [
                f"Binding freeze: {APPROVED} Approved for Notebook 04 first pass.",
                "Path features: zero Approved (all Evaluate Later due to representation confounding).",
                "Rejected: HTTPS-as-feature, live WHOIS/DNS/HTML, raw metadata predictors.",
            ],
            sty["BulletText"],
        )
    )
    story.append(Paragraph("2.3 Feature Engineering Design", sty["H2Custom"]))
    story.append(
        bullets(
            [
                "Primary extractors: Lexical, Domain, Keyword, Statistical.",
                "PathFeatureExtractor reserved under Future Extension Modules only.",
                "Identity vs model columns; metadata handling; matrix versioning; quality gates.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["notebooks/urls/03_eda.ipynb", "Executed EDA (frozen)"],
                ["reports/eda/*", "Figures + RQ8–RQ10 tables + summary JSON"],
                ["docs/research/feature_catalog_v2.md", f"Feature freeze {CATALOG_VERSION}"],
                ["docs/research/feature_engineering_design.md", "Notebook 04 blueprint"],
                ["docs/report-figures/v04/*.png", "Milestone diagrams"],
                ["docs/Project_Report_v04.md|.pdf", "This report"],
                ["scripts/generate_project_report_v04*.py", "Figure + PDF generators"],
            ],
            [3.1 * inch, 3.5 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Change"],
                ["feature_catalog_v2.md", "Added Project Freeze Status"],
                [
                    "feature_engineering_design.md",
                    "Architecture refinements + freeze (no decision changes)",
                ],
                ["03_eda.ipynb", "Completed/executed prior to this documentation"],
            ],
            [2.6 * inch, 4.0 * inch],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(Paragraph("5.1 Pipeline freeze status", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V04 / "v04_pipeline_freeze_status.png",
            "Figure 1. URL research pipeline freeze status at milestone v04.",
            sty,
            width=6.2 * inch,
            aspect=0.58,
        )
    )

    story.append(Paragraph("5.2 Catalog decision counts", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V04 / "v04_catalog_decision_counts.png",
            "Figure 2. Feature Catalog v2 decisions by category (18 / 20 / 14).",
            sty,
            width=6.2 * inch,
            aspect=0.58,
        )
    )

    story.append(Paragraph("5.3 Approved feature set (first pass)", sty["H2Custom"]))
    story.append(
        styled_table(
            [
                ["Priority", "Category", "Features"],
                ["1", "Lexical (7)", "url_length, num_dots, num_digits, num_hyphens, num_underscores, has_at_symbol, has_ip_address"],
                ["2", "Domain (1)", "domain_length"],
                ["3", "Keywords (8)", "kw_login, kw_verify, kw_secure, kw_account, kw_update, kw_bank, kw_password, keyword_hit_count"],
                ["4", "Statistical (2)", "digit_ratio, alpha_ratio"],
            ],
            [0.7 * inch, 1.3 * inch, 4.6 * inch],
        )
    )

    story.append(Paragraph("5.4 Extractor architecture", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V04 / "v04_extractor_architecture.png",
            "Figure 3. Primary FeatureExtractor modules; Path reserved for future extension.",
            sty,
            width=6.2 * inch,
            aspect=0.60,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5.5 Feature matrix layout", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V04 / "v04_feature_matrix_layout.png",
            "Figure 4. Identity columns vs 18 model feature columns for url_features_v1.csv.",
            sty,
            width=6.2 * inch,
            aspect=0.54,
        )
    )

    story.append(Paragraph("5.6 Quality and Notebook 05 pipelines", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V04 / "v04_quality_and_selection_pipelines.png",
            "Figure 5. Notebook 04 quality gate and Notebook 05 selection pipeline.",
            sty,
            width=6.3 * inch,
            aspect=0.52,
        )
    )

    story.append(Paragraph("5.7 EDA reproducibility controls", sty["H2Custom"]))
    story.append(
        styled_table(
            [
                ["Control", "Value"],
                ["Master rows", MASTER_ROWS],
                ["Plot sample n", PLOT_SAMPLE],
                ["MWU max per class", MWU_MAX],
                ["Random seed", SEED],
                ["EDA generated (UTC)", EDA_GENERATED],
                ["Master SHA-256", MASTER_SHA],
            ],
            [2.0 * inch, 4.6 * inch],
        )
    )

    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Freeze Catalog v2 before any Feature Engineering implementation.",
                "Reject HTTPS and live host/content features for offline reproducibility and fairness.",
                "Defer path features due to URL-vs-domain representation confounding.",
                "Keep identity and protocol metadata out of predictive inputs.",
                "Require Notebook 05 usefulness evaluation before baseline modelling.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "URL-vs-domain representation confounding for path/query signals.",
                "Extreme class imbalance affecting naive metrics and plot density.",
                "Risk of implementing Path extractors despite zero Approved path features.",
                "Need to refine architecture docs without altering research decisions.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "EDA bias register (RQ9) and FE recommendations (RQ10) as Catalog inputs.",
                "Catalog v2 Approved-only first pass of 18 offline features.",
                "PathFeatureExtractor moved to Future Extension Modules.",
                "Identity/model split, versioning, quality verification, and freeze statements.",
            ],
            sty["BulletText"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("9. Screenshots / Diagrams (EDA evidence sample)", sty["H1Custom"]))
    story.extend(
        maybe_image(
            FIG_EDA / "rq2_class_imbalance.png",
            "Figure 6. RQ2 class imbalance on the master dataset.",
            sty,
            width=5.8 * inch,
            aspect=0.55,
        )
    )
    story.extend(
        maybe_image(
            FIG_EDA / "rq3_url_length_boxplot.png",
            "Figure 7. RQ3 URL length contrast (phishing vs legitimate).",
            sty,
            width=5.8 * inch,
            aspect=0.55,
        )
    )
    story.extend(
        maybe_image(
            FIG_EDA / "rq5_keyword_rates.png",
            "Figure 8. RQ5 phishing keyword presence rates.",
            sty,
            width=5.8 * inch,
            aspect=0.55,
        )
    )
    story.extend(
        maybe_image(
            FIG_EDA / "rq7_submission_timeline.png",
            "Figure 9. RQ7 PhishTank submission timeline (adaptive-learning relevance).",
            sty,
            width=5.8 * inch,
            aspect=0.48,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Implement Notebook 04 Feature Engineering for Approved features only.",
                "Export url_features_v1.csv with validation, statistics, and extraction summary.",
                "Run Notebook 05 preparation: correlation, redundancy, MI, importance, selection.",
                "Train baselines only after a final training dataset is selected.",
                "Promote Evaluate Later items only via Catalog v2.x with new evidence.",
                "Issue Project Report v05 after Feature Engineering completes.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Location", "Milestone"],
                ["v01", "progress-report/…v1.pdf", "Initial progress snapshot"],
                ["v02", "docs/Project_Report_v02.pdf", "Dataset Study + scaffolding"],
                ["v03", "docs/Project_Report_v03.pdf", "Preprocessing + Catalog v1 + master"],
                ["v04", "docs/Project_Report_v04.pdf", "EDA + Catalog v2 + FE Design freeze"],
            ],
            [0.7 * inch, 2.3 * inch, 3.6 * inch],
        )
    )

    story.append(Paragraph("12. Image Asset Locations", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Milestone diagrams: <font face='Courier' size='8'>docs/report-figures/v04/</font>. "
            "EDA figures: <font face='Courier' size='8'>reports/eda/</font>. "
            "Prior reports retained under <font face='Courier' size='8'>docs/</font>.",
            sty["BodyJust"],
        )
    )
    story.append(Spacer(1, 0.15 * inch))
    story.append(
        Paragraph(
            "<i>Generated for the Adaptive Phishing Detection Framework. "
            "Previous reports are retained and not overwritten.</i>",
            sty["Caption"],
        )
    )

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
    doc.build(story)


def main() -> None:
    # Ensure figures exist
    from generate_project_report_v04_figures import main as make_figs

    make_figs()
    md = build_markdown()
    OUT_MD.write_text(md, encoding="utf-8")
    build_pdf()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
