"""Generate docs/Project_Report_v06.md and .pdf — Notebooks 04 & 05 freeze."""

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
FIG = DOCS / "report-figures" / "v06"
OUT_PDF = DOCS / "Project_Report_v06.pdf"
OUT_MD = DOCS / "Project_Report_v06.md"

DOCS.mkdir(parents=True, exist_ok=True)

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v06"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "Notebook 04 Feature Matrix Export + Notebook 05 Dataset Preparation "
    "& Stratified Splitting (ML-Ready Freeze)"
)

MASTER_ROWS = "1,064,586"
PHISH_ROWS = "65,210"
TRANCO_ROWS = "999,376"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"
RATIO = "15.326 : 1"
MASTER_VERSION = "url_master_v1.0.0"
FEATURE_MATRIX = "url_features_v1.csv"
CATALOG_VERSION = "2.0.0"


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

This milestone completes the operational hand-off from the frozen Feature Engineering **package** (Project Report v05) to **ML-ready datasets**.

Work completed since Project Report v05:

1. **Notebook 04 — Feature Engineering (production):** Orchestration-only notebook loads the master dataset, calls the frozen FE package, validates the in-memory matrix, and exports `{FEATURE_MATRIX}` (**{MASTER_ROWS} × 21**).
2. **Production verification:** Schema validation **PASS**, value validation **PASS**, **0** nulls, Catalog v2 alignment confirmed; extraction ≈ 32.7 s, validation ≈ 27.3 s.
3. **Notebook 05 — Dataset Preparation & Splitting:** Loads the frozen feature matrix (never regenerates features), converts nine boolean columns to `0`/`1`, holds out a stratified **demo_stream** (n = 1,000, `random_state = 42`), then stratified **80% / 10% / 10%** train / validation / test on the remainder.
4. **Mutual exclusivity verified:** No URL appears in more than one of train, validation, test, or demo_stream.
5. **Reports exported:** `reports/feature-engineering/*` and `reports/dataset/*` for V&V and dissertation evidence.
6. **FE package untouched:** `src/feature_engineering/` remains frozen; Notebook 04 only consumes it; Notebook 05 only consumes `{FEATURE_MATRIX}`.

**Master identity unchanged:** `{MASTER_VERSION}`; rows={MASTER_ROWS}; phishing={PHISH_ROWS}; benign={TRANCO_ROWS}; ratio ≈ {RATIO}; SHA-256 `{MASTER_SHA}`.

**Phase status:** Feature Engineering **matrix** and **ML splits** are frozen. Next phase is Notebook 06 — Baseline Model Comparison (**no training in this milestone**).

**Pipeline numbering note:** Notebook 05 is now **Dataset Preparation & Splitting** (not model training). An empty legacy placeholder `05_model_training.ipynb` remains unused; baseline training belongs in Notebook 06.

---

## 2. Objectives Completed

1. Execute production feature extraction over the full master dataset without modifying FE package code.
2. Export a validated, frozen feature matrix suitable for all downstream ML notebooks.
3. Convert boolean features to integer `0`/`1` for sklearn compatibility.
4. Create a stratified demo stream for FastAPI/React demonstration only (excluded from training).
5. Produce reproducible stratified train / validation / test splits (`random_state = 42`).
6. Prove mutual URL exclusivity and preserve class rates (~6.13% phishing).
7. Generate machine-readable statistics and split summaries under `reports/`.
8. Document readiness for baseline model comparison without scaling, SMOTE, or feature selection.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/urls/04_feature_engineering.ipynb` | Production FE orchestration (dev + prod modes) |
| `notebooks/urls/05_dataset_preparation.ipynb` | Dataset prep, boolean conversion, stratified splits |
| `scripts/generate_notebook_04_feature_engineering.py` | Notebook 04 generator |
| `scripts/generate_notebook_05_dataset_preparation.py` | Notebook 05 generator |
| `datasets/processed/urls/url_features_v1.csv` | Frozen feature matrix (1,064,586 × 21) |
| `datasets/processed/urls/url_features_sample.csv` | Dev-mode sample matrix |
| `datasets/ml/train.csv` | Stratified training set (850,868) |
| `datasets/ml/validation.csv` | Stratified validation set (106,359) |
| `datasets/ml/test.csv` | Stratified test set (106,359) |
| `datasets/ml/demo_stream.csv` | Demo hold-out (1,000) for API/UI only |
| `reports/feature-engineering/validation_report.json` | Production schema/value gate result |
| `reports/feature-engineering/feature_statistics.json` | Feature descriptive statistics |
| `reports/feature-engineering/extraction_summary.json` | Timing and I/O provenance |
| `reports/dataset/split_summary.json` | Split method, sizes, class rates |
| `reports/dataset/dataset_statistics.json` | Global dataset statistics |
| `docs/report-figures/v06/*.png` | Milestone diagrams |
| `docs/Project_Report_v06.md` / `.pdf` | This report |
| `scripts/generate_project_report_v06*.py` | Figure + PDF generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `notebooks/urls/04_feature_engineering.ipynb` | Implemented and executed (replaced empty placeholder) |
| FE package (`src/feature_engineering/*`) | **Not modified** (frozen since v05) |
| Feature Catalog / FE Design docs | **Not redefined** (still Catalog v2 authority) |

Prior reports (`Project_Report_v02`–`v05`) are retained and not overwritten.

---

## 5. Technical Implementation

### 5.1 Notebook 04 — Feature matrix export

```text
url_dataset_processed.csv (master)
        ↓
build_feature_matrix()  [frozen FE package]
        ↓
validate schema + values (in-memory)
        ↓
url_features_v1.csv  +  reports/feature-engineering/*
```

**Production outcomes**

| Metric | Value |
|--------|------:|
| Rows | {MASTER_ROWS} |
| Columns | 21 (3 identity + 18 model features) |
| Schema validation | PASS |
| Value validation | PASS |
| Null counts | 0 (all columns) |
| Extraction time | ≈ 32.7 s |
| Validation time | ≈ 27.3 s |
| Output size | ≈ 126.7 MB |

**Identity columns:** `url`, `label`, `source`  
**Model features (18):** Catalog v2 Approved set only (lexical 7, domain 1, keyword 8, statistical 2).

Development mode exports `url_features_sample.csv` for fast iteration; production sets `DEVELOPMENT_MODE = False`.

### 5.2 Notebook 05 — Dataset preparation algorithm

1. Load `{FEATURE_MATRIX}` (no feature regeneration).
2. Fail-fast validation: 21 columns, expected names, no missing values, no duplicate URLs, labels ∈ {{0, 1}}.
3. Convert booleans to integers: `has_at_symbol`, `has_ip_address`, `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`.
4. Stratified demo hold-out: n = 1,000, `random_state = 42`, shuffle.
5. Remove demo rows from the pool.
6. Stratified split of remainder: train 80% → then split the 20% hold-out into validation 50% / test 50% (overall 10% / 10%), `random_state = 42`.
7. Verify mutual URL exclusivity across all four exports.
8. Write CSVs under `datasets/ml/` and JSON reports under `reports/dataset/`.

### 5.3 Final ML dataset sizes

| Dataset | Rows | Legitimate | Phishing | Phishing % |
|---------|-----:|----------:|---------:|-----------:|
| Original matrix | 1,064,586 | 999,376 | 65,210 | 6.125% |
| demo_stream | 1,000 | 939 | 61 | 6.100% |
| train | 850,868 | 798,749 | 52,119 | 6.125% |
| validation | 106,359 | 99,844 | 6,515 | 6.125% |
| test | 106,359 | 99,844 | 6,515 | 6.125% |

**Mutual exclusivity:** verified `true` (zero URL overlap).

### 5.4 Column roles for future notebooks

| Role | Columns | Rule |
|------|---------|------|
| Metadata | `url`, `source` | Never model inputs; retained for audit, FastAPI responses, React demo |
| Target | `label` | Supervised learning target |
| Model features | 18 engineered features | Sole predictive inputs for Notebooks 06+ |

### 5.5 Explicitly out of scope (this milestone)

No scaling / normalisation / standardisation; no feature selection; no SMOTE or resampling; no model training, comparison, tuning, cross-validation, or SHAP.

---

## 6. Research Decisions

1. **Consume frozen package only:** Notebook 04 must not re-implement extractors; Notebook 05 must not regenerate features.
2. **Validate before export (NB04):** schema/value gates run in-memory so defective matrices never become the frozen CSV.
3. **Boolean → int conversion in NB05:** ensures sklearn-friendly dtypes after CSV round-trips without changing FE package contracts.
4. **Demo hold-out first:** demonstration traffic cannot leak into train/val/test; demo is not a drift simulator (drift deferred to adaptive learning).
5. **Stratified splits with fixed seed:** `random_state = 42` for dissertation reproducibility.
6. **Preserve class imbalance:** no oversampling/undersampling at prep time; imbalance handling (if any) is a modelling decision in later notebooks.
7. **Retain metadata in ML CSVs:** supports explainability, API payloads, and audit trails without feeding `url`/`source` to models.
8. **Pipeline renumbering:** Dataset Preparation is Notebook 05; baseline models start at Notebook 06.

---

## 7. Challenges Encountered

1. Empty Notebook 04 placeholder after package freeze required a full orchestration notebook without touching FE code.
2. CSV round-trip risk for boolean dtypes (package may emit bool; sklearn prefers 0/1 integers).
3. Need to exclude demo URLs from learning sets without breaking stratification.
4. Legacy empty `05_model_training.ipynb` conflicts with the updated pipeline naming for Notebook 05.
5. Extremely large feature matrix (~127 MB / ~1.06M rows) requires timed production execution and clear progress logging.
6. Research honesty: Tranco↔legitimate and PhishTank↔phishing coupling means lexical features can be highly separable — metrics in Notebook 06 must be interpreted carefully (documented for later evaluation discussion).

---

## 8. Solutions Implemented

1. Built production-quality Notebook 04 with development/production modes, logging, fail-fast validation, and reproducible reports.
2. Converted nine boolean columns to `0`/`1` in Notebook 05 after load validation.
3. Stratified demo sample (n = 1,000) removed before train/val/test splitting; exclusivity asserted programmatically.
4. Named the active notebook `05_dataset_preparation.ipynb`; left legacy placeholder unused (cleanup optional later).
5. Captured timings and validation evidence in JSON reports for V&V.
6. Confirmed ML readiness checks: numeric features, no nulls, mutually exclusive splits, preserved class rates — without claiming real-world universality of future model scores.

---

## 9. Screenshots / Diagrams

Milestone diagrams (`docs/report-figures/v06/`):

- `v06_progress_timeline.png`
- `v06_notebook04_flow.png`
- `v06_notebook05_split_flow.png`
- `v06_split_sizes.png`
- `v06_class_balance.png`
- `v06_pipeline_status.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. Implement **Notebook 06 — Baseline Model Comparison** using `datasets/ml/train.csv` / `validation.csv` / `test.csv`.
2. Train baselines only on the **18 model features** (drop `url`, `source` from `X`).
3. Compare Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, and MLP.
4. Prefer **PR-AUC, F1, recall/precision** over accuracy alone (majority baseline ≈ 93.9%).
5. Document source–label coupling limitations when interpreting strong lexical separation.
6. Proceed to Notebook 07 (selection + hyperparameter tuning) after baselines are frozen.
7. Optionally remove or rename unused `05_model_training.ipynb` placeholder to avoid confusion.
8. Issue Project Report v07 after baseline comparison completes.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/…v1.pdf` | Initial progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | Dataset Study + scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Preprocessing + Catalog v1 + master |
| v04 | `docs/Project_Report_v04.pdf` | EDA + Catalog v2 + FE Design freeze |
| v05 | `docs/Project_Report_v05.pdf` | FE package implementation + V&V freeze |
| **v06** | `docs/Project_Report_v06.pdf` (this document) | NB04 feature matrix + NB05 ML splits freeze |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v06/`

Prior report figures under `docs/report-figures/v04/` and `v05/` are retained.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / progress chapters.*
"""


def build_pdf() -> None:
    sty = styles()
    story: list = []

    story.append(Paragraph(TITLE, sty["CoverTitle"]))
    story.append(Paragraph(f"Project Report {VERSION}", sty["CoverSub"]))
    story.append(Paragraph(MILESTONE, sty["CoverSub"]))
    story.append(
        Paragraph(
            f"Date: {REPORT_DATE} (UTC) &nbsp;&nbsp;|&nbsp;&nbsp; Branch: feature/url-pipeline",
            sty["CoverSub"],
        )
    )
    story.append(Paragraph("Author: Banujan Ravishankar", sty["CoverSub"]))
    story.append(Spacer(1, 0.2 * inch))
    story.extend(
        maybe_image(
            FIG / "v06_progress_timeline.png",
            "Figure 1. Progress timeline — v06 completes Notebooks 04 and 05.",
            sty,
            aspect=0.48,
        )
    )

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This milestone completes the operational hand-off from the frozen Feature Engineering "
            f"package (Project Report v05) to ML-ready datasets. Notebook 04 exported "
            f"<b>{FEATURE_MATRIX}</b> ({MASTER_ROWS} × 21) with schema/value validation PASS. "
            "Notebook 05 converted boolean features to integers, held out a stratified demo stream "
            "(n = 1,000), and produced mutually exclusive stratified train/validation/test splits "
            f"(random_state = 42). Master identity remains {MASTER_VERSION}; SHA-256 "
            f"<font size='7'>{MASTER_SHA}</font>. No model training was performed.",
            sty["BodyJust"],
        )
    )
    story.append(
        bullets(
            [
                "NB04: production feature matrix export; FE package untouched.",
                "NB05: demo hold-out + 80/10/10 stratified ML CSVs; exclusivity verified.",
                "Reports under reports/feature-engineering/ and reports/dataset/.",
                "Next: Notebook 06 baseline comparison (not in this milestone).",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Production extraction of all 18 Approved features over the full master.",
                "In-memory schema/value validation before freezing the feature CSV.",
                "Boolean → 0/1 conversion for sklearn readiness.",
                "Stratified demo_stream (1,000) excluded from learning sets.",
                "Reproducible 80/10/10 stratified splits with mutual URL exclusivity.",
                "JSON evidence packs for V&amp;V and dissertation appendices.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["notebooks/urls/04_feature_engineering.ipynb", "FE orchestration (prod)"],
                ["notebooks/urls/05_dataset_preparation.ipynb", "Prep + stratified splits"],
                ["datasets/processed/urls/url_features_v1.csv", "Frozen feature matrix"],
                ["datasets/ml/train|validation|test|demo_stream.csv", "ML / demo exports"],
                ["reports/feature-engineering/*.json", "FE V&V evidence"],
                ["reports/dataset/*.json", "Split + dataset statistics"],
                ["docs/report-figures/v06/*.png", "Milestone diagrams"],
                ["scripts/generate_project_report_v06*.py", "Report generators"],
            ],
            [3.3 * inch, 3.2 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Notebook 04 was implemented and executed (previously an empty placeholder). "
            "The Feature Engineering package under <b>src/feature_engineering/</b> was "
            "<b>not modified</b> (frozen since v05). Prior reports v02–v05 are retained.",
            sty["BodyJust"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(Paragraph("5.1 Notebook 04 — Feature matrix export", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v06_notebook04_flow.png",
            "Figure 2. Notebook 04 production orchestration flow.",
            sty,
            aspect=0.62,
        )
    )
    story.append(
        styled_table(
            [
                ["Metric", "Value"],
                ["Rows", MASTER_ROWS],
                ["Columns", "21 (3 identity + 18 features)"],
                ["Schema / values", "PASS / PASS"],
                ["Nulls", "0"],
                ["Extract / validate", "≈ 32.7 s / ≈ 27.3 s"],
                ["Output size", "≈ 126.7 MB"],
            ],
            [2.4 * inch, 4.1 * inch],
        )
    )

    story.append(Paragraph("5.2 Notebook 05 — Split algorithm", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v06_notebook05_split_flow.png",
            "Figure 3. Stratified demo hold-out then 80/10/10 ML splits.",
            sty,
            aspect=0.58,
        )
    )
    story.append(
        Paragraph(
            "Boolean columns converted to integers: has_at_symbol, has_ip_address, "
            "kw_login, kw_verify, kw_secure, kw_account, kw_update, kw_bank, kw_password. "
            "Metadata columns url and source are retained but must never be used as model inputs.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5.3 Final dataset sizes", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v06_split_sizes.png",
            "Figure 4. Absolute sizes and train/val/test proportions.",
            sty,
            aspect=0.48,
        )
    )
    story.append(
        styled_table(
            [
                ["Dataset", "Rows", "Legitimate", "Phishing", "Phish %"],
                ["Original", "1,064,586", "999,376", "65,210", "6.125"],
                ["demo_stream", "1,000", "939", "61", "6.100"],
                ["train", "850,868", "798,749", "52,119", "6.125"],
                ["validation", "106,359", "99,844", "6,515", "6.125"],
                ["test", "106,359", "99,844", "6,515", "6.125"],
            ],
            [1.3 * inch, 1.2 * inch, 1.2 * inch, 1.1 * inch, 1.0 * inch],
        )
    )
    story.append(Spacer(1, 0.08 * inch))
    story.extend(
        maybe_image(
            FIG / "v06_class_balance.png",
            "Figure 5. Class counts and phishing-rate preservation across splits.",
            sty,
            aspect=0.48,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Consume frozen FE package only; never regenerate features in Notebook 05.",
                "Validate in-memory before freezing url_features_v1.csv.",
                "Convert booleans to 0/1 after load for sklearn compatibility.",
                "Hold out demo_stream before train/val/test to prevent demo leakage.",
                "Use stratified splits with random_state = 42 for reproducibility.",
                "Preserve natural class imbalance (no SMOTE at preparation time).",
                "Keep url/source for audit and APIs; exclude them from model X.",
                "Renumber pipeline: Notebook 05 = dataset prep; Notebook 06 = baselines.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Empty NB04 placeholder after package freeze required orchestration-only design.",
                "Boolean dtype risk after CSV round-trip addressed in NB05 conversion step.",
                "Demo exclusion without breaking stratification.",
                "Legacy empty 05_model_training.ipynb naming conflict.",
                "Large matrix (~1.06M rows) required timed production run + logging.",
                "Source–label coupling may inflate later lexical model metrics (flagged for NB06).",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Production NB04 with dev/prod modes, validation-before-export, JSON reports.",
                "NB05 boolean conversion + stratified demo then 80/10/10 splits.",
                "Programmatic mutual-exclusivity assertion across four CSV exports.",
                "Active notebook named 05_dataset_preparation.ipynb.",
                "ML readiness confirmed: numeric features, no nulls, balanced rates preserved.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.append(
        Paragraph(
            "All milestone figures are stored under docs/report-figures/v06/ and selected "
            "figures are embedded in this PDF.",
            sty["BodyJust"],
        )
    )
    story.extend(
        maybe_image(
            FIG / "v06_pipeline_status.png",
            "Figure 6. Research pipeline status after milestone v06.",
            sty,
            aspect=0.58,
        )
    )

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Notebook 06: baseline comparison (LR, DT, RF, XGBoost, LightGBM, MLP).",
                "Train only on 18 engineered features; drop url and source from X.",
                "Report PR-AUC / F1 / recall — not accuracy alone (majority ≈ 93.9%).",
                "Discuss Tranco/PhishTank coupling when interpreting strong scores.",
                "Notebook 07: model selection and hyperparameter tuning.",
                "Optional cleanup of unused 05_model_training.ipynb placeholder.",
                "Issue Project Report v07 after baselines complete.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Location", "Milestone"],
                ["v01", "progress-report/…", "Initial snapshot"],
                ["v02", "docs/Project_Report_v02.pdf", "Dataset study"],
                ["v03", "docs/Project_Report_v03.pdf", "Preprocessing + master"],
                ["v04", "docs/Project_Report_v04.pdf", "EDA + Catalog v2 + FE Design"],
                ["v05", "docs/Project_Report_v05.pdf", "FE package + V&V freeze"],
                ["v06 (this)", "docs/Project_Report_v06.pdf", "NB04 matrix + NB05 splits"],
            ],
            [1.1 * inch, 2.4 * inch, 3.0 * inch],
        )
    )

    story.append(Paragraph("12. Images (separate PNG assets)", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Newly generated diagrams: docs/report-figures/v06/. Prior figures under "
            "v04/ and v05/ are retained and not overwritten.",
            sty["BodyJust"],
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
    md = build_markdown()
    OUT_MD.write_text(md, encoding="utf-8")
    build_pdf()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
