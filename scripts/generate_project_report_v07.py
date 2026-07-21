"""Generate docs/Project_Report_v07.md and .pdf — ML package + Notebook 06 baselines."""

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
FIG = DOCS / "report-figures" / "v07"
OUT_PDF = DOCS / "Project_Report_v07.pdf"
OUT_MD = DOCS / "Project_Report_v07.md"

DOCS.mkdir(parents=True, exist_ok=True)

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v07"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "src/ml Package v1.0.0 + Notebook 06 Baseline Model Comparison "
    "(Validation-Only Freeze)"
)

MASTER_ROWS = "1,064,586"
PHISH_ROWS = "65,210"
TRANCO_ROWS = "999,376"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"
RATIO = "15.326 : 1"
MASTER_VERSION = "url_master_v1.0.0"
CATALOG_VERSION = "2.0.0"
ML_PACKAGE_VERSION = "1.0.0"
TRAIN_N = "850,868"
VAL_N = "106,359"
FEATURES = "18"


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


def maybe_image(path: Path, caption: str, sty, width=6.1 * inch, aspect=0.52) -> list:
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

This milestone completes the transition from frozen ML-ready splits (Project Report v06) to a **reusable machine-learning package** and the first formal **baseline algorithm comparison**.

Work completed since Project Report v06:

1. **`src/ml` package v{ML_PACKAGE_VERSION}:** Implemented reusable modules for constants, data loading, baseline factories, metrics, train/evaluate, visualisation, and artefact I/O.
2. **Notebook 06 — Baseline Model Comparison:** Orchestration-only notebook trains six default algorithms on the full training set (`n = {TRAIN_N}`) and evaluates **validation only**.
3. **Validation-first protocol enforced:** `run_baselines(..., evaluate_splits=("validation",))` by default; the test set is loaded for integrity but **not scored** and **not used for selection**.
4. **Near-ceiling validation metrics:** All six models achieve F1 ≈ 0.999+; ranking differences are tiny absolute gaps (errors counted in single digits on {VAL_N} validation rows).
5. **Champion by protocol:** **XGBoost** ranks first by validation F1 with PR-AUC / training-time tie-breakers (tied F1 with LightGBM and Random Forest).
6. **Artefacts frozen under** `reports/baselines/`: `metrics.csv`, `metrics.json` (with experiment provenance), classification reports, ROC / PR / confusion figures.
7. **Research honesty retained (first-class limitation):** **Source–label coupling** (Tranco↔legitimate, PhishTank↔phishing) can inflate lexical separability. Near-perfect NB06 scores must **not** be oversold as open-web phishing robustness. Imbalance (~{RATIO}) was **not** remediated with SMOTE because minority-class failure is absent.
8. **FE package untouched:** `src/feature_engineering/` remains frozen; ML package imports Catalog v2 feature names only.

**Master identity unchanged:** `{MASTER_VERSION}`; rows={MASTER_ROWS}; phishing={PHISH_ROWS}; benign={TRANCO_ROWS}; ratio ≈ {RATIO}; SHA-256 `{MASTER_SHA}`.

**Phase status:** Baseline comparison **complete** (validation-only). Next phase is Notebook 07 — Hyperparameter Tuning on the selected booster family (not metric inflation).

**Standing limitation to carry forward (NB07–NB09 / dissertation):** source–label coupling remains an active threat to external validity until harder evaluation protocols are introduced.

---

## 2. Objectives Completed

1. Design and implement a maintainable `src/ml` package suitable for Notebooks 06–09 and FastAPI reuse.
2. Keep notebooks as orchestration layers (no duplicated training / plotting / persistence logic).
3. Load frozen splits via `load_ml_datasets(development_mode=False)` using only the {FEATURES} Catalog v2 model features as `X`.
4. Instantiate six default baselines via `get_baseline_models()` (library defaults; `random_state = 42`).
5. Train and evaluate with `run_baselines()` on **validation only**.
6. Publish a comparison table (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, train/predict time) sorted by F1.
7. Generate ROC, Precision–Recall, and confusion-matrix figures via `src.ml.visualization`.
8. Persist the experiment with `save_baseline_experiment()` (no model bundles required for NB06).
9. Document imbalance and evaluation decisions: no SMOTE/resampling; validation-first; interpret near-perfect scores cautiously.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/__init__.py` | Public API exports for the ML package |
| `src/ml/constants.py` | Seeds, paths, column contracts, report dirs |
| `src/ml/data.py` | ML CSV loading, validation, `MlDatasetBundle` |
| `src/ml/baselines.py` | Six baseline factories + registry |
| `src/ml/metrics.py` | Binary classification metrics (F1, ROC/PR-AUC, CM) |
| `src/ml/train_eval.py` | `run_model` / `run_baselines` (validation-first) |
| `src/ml/visualization.py` | ROC / PR / confusion plotting helpers |
| `src/ml/io.py` | Metrics, figures, classification reports, model bundles |
| `notebooks/urls/06_baseline_model_comparison.ipynb` | Executed baseline comparison notebook |
| `scripts/generate_notebook_06_baseline_comparison.py` | Notebook 06 generator |
| `reports/baselines/metrics.csv` | Flat validation metrics table |
| `reports/baselines/metrics.json` | Nested metrics + experiment provenance |
| `reports/baselines/classification_reports/*.json` | Per-model classification reports |
| `reports/baselines/roc/*.png` | Per-model + comparison ROC figures |
| `reports/baselines/pr/*.png` | Per-model + comparison PR figures |
| `reports/baselines/confusion_matrices/*.png` | Per-model confusion matrices |
| `docs/report-figures/v07/*.png` | Milestone diagrams for this report |
| `docs/Project_Report_v07.md` / `.pdf` | This report |
| `scripts/generate_project_report_v07*.py` | Figure + PDF generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `requirements.txt` | Added runtime dependencies for XGBoost / LightGBM (used by baselines) |
| `src/feature_engineering/*` | **Not modified** (frozen since v05) |
| `datasets/ml/*` | **Not regenerated** (frozen since v06) |
| Feature Catalog / FE Design docs | **Not redefined** (Catalog v{CATALOG_VERSION} remains authority) |

Prior reports (`Project_Report_v02`–`v06`) are retained and not overwritten.

---

## 5. Technical Implementation

### 5.1 `src/ml` package architecture

```text
datasets/ml/{{train,validation,test}}.csv
        ↓
src.ml.data.load_ml_datasets(development_mode=False)
        ↓
src.ml.baselines.get_baseline_models()
        ↓
src.ml.train_eval.run_baselines(evaluate_splits=("validation",))
        ↓
src.ml.visualization  +  src.ml.io.save_baseline_experiment()
        ↓
reports/baselines/*
```

**Module responsibilities**

| Module | Responsibility |
|--------|----------------|
| `constants` | `RANDOM_STATE=42`, paths, `MODEL_FEATURE_COLUMNS` from FE package |
| `data` | Load/validate ML CSVs; drop `url`/`source` from `X`; optional train subsample |
| `baselines` | Unfitted LR, DT, RF, XGBoost, LightGBM, MLP with default hyperparameters |
| `metrics` | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix |
| `train_eval` | Fit, predict, evaluate; StandardScaler for LR/MLP only (fit on train) |
| `visualization` | ROC, PR, confusion, comparison overlays |
| `io` | Persist metrics/figures/reports; `ModelBundle` API for later FastAPI use |

**Scaling policy:** only Logistic Regression and MLP use `StandardScaler` fitted on training features inside `train_eval`. Tree/boosting models receive raw numeric features.

**Development mode:** package default `DEVELOPMENT_MODE = False`. Notebooks must opt in explicitly for subsampled training.

### 5.2 Notebook 06 — baseline comparison algorithm

1. Configure `USE_DEVELOPMENT_MODE = False`, `EVALUATE_SPLITS = ("validation",)`.
2. Load ML bundle; assert `url` / `source` / `label` absent from `X`; assert {FEATURES} Catalog features.
3. Build six unfitted estimators via `get_baseline_models(random_state=42)`.
4. Run `run_baselines(...)` on the full train set; assert only `validation` metrics exist.
5. Flatten metrics with `results_to_metrics_frame`; sort by F1 ↓, then PR-AUC ↓, then training time ↑.
6. Plot per-model ROC / PR / confusion matrices and comparison overlays.
7. Persist via `save_baseline_experiment` under `reports/baselines/`.
8. Discuss strongest/weakest models and precision/recall trade-offs using **validation only**.

### 5.3 Validation results (production run)

Training used the full stratified train split (`n = {TRAIN_N}`, `development_mode = false`).  
Evaluation used validation only (`n = {VAL_N}`, phishing rate ≈ 6.125%).

| Rank | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train (s) | FP | FN |
|------|-------|----------|-----------|--------|-----|---------|--------|-----------|----|----|
| 1 | XGBoost | 0.999991 | 0.999847 | 1.000000 | 0.999923 | 1.000000 | 1.000000 | 2.05 | 1 | 0 |
| 2 | LightGBM | 0.999991 | 0.999847 | 1.000000 | 0.999923 | 1.000000 | 1.000000 | 2.93 | 1 | 0 |
| 3 | Random Forest | 0.999991 | 1.000000 | 0.999847 | 0.999923 | 1.000000 | 1.000000 | 27.19 | 0 | 1 |
| 4 | MLP | 0.999981 | 0.999693 | 1.000000 | 0.999847 | 1.000000 | 1.000000 | 32.05 | 2 | 0 |
| 5 | Decision Tree | 0.999981 | 0.999847 | 0.999847 | 0.999847 | 0.999918 | 0.999702 | 1.70 | 1 | 1 |
| 6 | Logistic Regression | 0.999906 | 0.998773 | 0.999693 | 0.999233 | 0.999979 | 0.999327 | 1.61 | 8 | 2 |

**Interpretation:** predictive gaps are negligible; training-time differences are the main practical separator. RF offers perfect precision (0 FP) at one missed phishing URL; XGBoost/LightGBM offer perfect recall (0 FN) at one false alarm.

---

## 6. Research Decisions

1. **Validation-only ranking in NB06:** prevents test leakage into algorithm selection; test remains reserved for Notebook 08.
2. **Default hyperparameters only:** NB06 is a fair algorithm-family comparison, not a tuning contest (tuning deferred to NB07).
3. **No SMOTE / undersampling:** class imbalance (~{RATIO}) is treated as a realistic phishing prior. NB06 shows no majority-class collapse (phishing recall ≈ 1.0; PR-AUC ≈ 1.0). Resampling is therefore not required for remediation.
4. **No class weighting in the mainline experiment:** weighting is deferred; optional later ablation only if needed for dissertation sensitivity analysis.
5. **Imbalance-aware reporting:** F1 and PR-AUC preferred over accuracy alone (majority baseline ≈ 93.9%).
6. **Orchestration-only notebooks:** all reusable logic lives in `src/ml` for FastAPI reuse and maintainability.
7. **Model bundles not saved in NB06:** persistence of scaler+estimator deferred until a champion is selected after tuning.
8. **Source–label coupling documented as a standing limitation (see §6.1):** near-ceiling lexical metrics must be interpreted with this bias in mind; they do not by themselves prove real-world phishing robustness.

### 6.1 Source–label coupling (critical validity threat)

This limitation is elevated to a **named research risk** for all modelling milestones from Notebook 06 onward.

| Corpus source | Assigned label | Coupling |
|---------------|----------------|----------|
| Tranco top-domain list | `label = 0` (legitimate) | source ≡ legitimate by construction |
| PhishTank verified URLs | `label = 1` (phishing) | source ≡ phishing by construction |

**What is true**
- Models do **not** receive `source` as an input feature (`url` / `source` are excluded from `X`).
- Under Catalog v2 lexical/domain/keyword/statistical features, classes are highly separable on this frozen corpus.
- NB06 therefore demonstrates strong performance **under this dataset construction**.

**What must not be claimed**
- That F1 ≈ 0.999+ proves a general open-web phishing detector.
- That algorithm choice alone explains the ceiling (construction bias can dominate).
- That imbalance handling (SMOTE/weights) is the missing novelty when the real issue is validity.

**Dissertation / future-notebook contract**
- Disclose coupling in every results chapter that cites NB06–NB08 metrics.
- Prefer harder protocols later (temporal holdouts, cross-source stress tests, error audits) over vanity tuning.
- Notebook 08 must include an explicit limitations subsection on source–label coupling.

---

## 7. Challenges Encountered

1. **Ceiling effect:** all models saturate validation metrics, making algorithm ranking scientifically soft if judged only by F1.
2. **F1 ties among boosters/RF:** identical F1 values required deterministic secondary sort keys (PR-AUC, training time).
3. **Notebook discussion typo during first execute:** `DataFrame.assign[:, ...]` raised `TypeError`; fixed to `.loc` and re-executed.
4. **Imbalance narrative pressure:** common practice suggests SMOTE/class weights, but empirical evidence did not show minority failure — risk of ritual methodology without hypothesis.
5. **Source–label coupling (primary scientific challenge):** Tranco↔legitimate and PhishTank↔phishing are coupled by construction. Lexical models can learn corpus-style separation that co-occurs with label, producing near-perfect metrics that overstate real-world difficulty. This is a **threat to external validity**, not a training bug.
6. **Dependency management:** XGBoost/LightGBM required as first-class baseline libraries alongside scikit-learn.

---

## 8. Solutions Implemented

1. Built `src/ml` with clear module boundaries and a validation-first `run_baselines` default.
2. Enforced feature contract by importing `APPROVED_MODEL_FEATURES` from the frozen FE package.
3. Ranked models by F1 with mergesort + PR-AUC / training-time tie-breakers for reproducibility.
4. Saved full provenance in `metrics.json` (`development_mode`, `training_sample_size`, `evaluate_splits`, framework versions).
5. Documented imbalance decision explicitly: preserve natural prior; use imbalance-aware metrics; reject SMOTE for this corpus unless a harder evaluation later shows minority failure.
6. **Documented source–label coupling as a standing limitation** in this milestone report (dedicated section §6.1 + figure), to be restated in Notebooks 07–08 and the dissertation limitations chapter.
7. Kept FE/data freezes intact; NB06 consumes frozen ML CSVs only.
8. Generated dissertation-ready figures under `docs/report-figures/v07/` and baseline plots under `reports/baselines/`.

---

## 9. Screenshots / Diagrams

Milestone diagrams (`docs/report-figures/v07/`):

- `v07_progress_timeline.png`
- `v07_ml_package_architecture.png`
- `v07_notebook06_flow.png`
- `v07_validation_f1_ranking.png`
- `v07_training_time.png`
- `v07_error_counts.png`
- `v07_pipeline_status.png`
- `v07_research_decisions.png`
- `v07_source_label_coupling.png` **(critical limitation figure)**

Experiment figures (`reports/baselines/`):

- `roc/*.png`, `pr/*.png`, `confusion_matrices/*.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. Implement **Notebook 07 — Hyperparameter Tuning** for the primary champion family (**XGBoost**; LightGBM as alternate).
2. Keep success criteria for NB07 as **stability / efficiency / threshold behaviour**, not vanity metric inflation beyond 0.9999.
3. Retain Logistic Regression as an untuned linear reference for later explainability.
4. Optional short ablation: class-weighted vs unweighted on LR + XGBoost (sensitivity only).
5. Optional validation threshold / operating-point study (cost-sensitive phishing trade-offs).
6. Implement **Notebook 08 — Final Evaluation & Explainability** with a single frozen test evaluation + SHAP + **mandatory source–label coupling limitations subsection**.
7. Implement **Notebook 09 — Adaptive Learning** using temporal/protocol metadata retained upstream.
8. Optionally remove/rename unused `05_model_training.ipynb` placeholder.
9. **Carry-forward documentation rule:** every future milestone report that cites NB06+ metrics must restate source–label coupling as a validity threat.
10. Issue Project Report v08 after tuning completes.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/…v1.pdf` | Initial progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | Dataset Study + scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Preprocessing + Catalog v1 + master |
| v04 | `docs/Project_Report_v04.pdf` | EDA + Catalog v2 + FE Design freeze |
| v05 | `docs/Project_Report_v05.pdf` | FE package implementation + V&V freeze |
| v06 | `docs/Project_Report_v06.pdf` | NB04 feature matrix + NB05 ML splits freeze |
| **v07** | `docs/Project_Report_v07.pdf` (this document) | `src/ml` package + NB06 baseline comparison |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v07/`

Including the dedicated critical-limitation asset:

`docs/report-figures/v07/v07_source_label_coupling.png`

Prior report figures under `docs/report-figures/v04/`, `v05/`, and `v06/` are retained.  
Baseline experiment figures under `reports/baselines/` are retained as scientific evidence artefacts.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / progress / results chapters.*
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
    story.append(Paragraph(MILESTONE, sty["CoverSub"]))
    story.append(
        Paragraph(
            f"Date: {REPORT_DATE} (UTC) &nbsp;|&nbsp; Branch: feature/url-pipeline",
            sty["CoverSub"],
        )
    )
    story.append(Spacer(1, 8))
    story.extend(
        maybe_image(
            FIG / "v07_progress_timeline.png",
            "Figure 1. Research progress timeline highlighting the v07 milestone.",
            sty,
            aspect=0.45,
        )
    )

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This milestone delivers the reusable <b>src/ml</b> package "
            f"(v{ML_PACKAGE_VERSION}) and completes <b>Notebook 06 — Baseline Model "
            "Comparison</b> on frozen ML splits. Six default algorithms were trained "
            f"on the full training set (n = {TRAIN_N}) and ranked on validation only "
            f"(n = {VAL_N}). All models reach near-ceiling F1 (≈ 0.999+). XGBoost "
            "ranks first under the F1 / PR-AUC / training-time protocol. No SMOTE, "
            "no test-set selection, and no hyperparameter tuning were performed. "
            "<b>Source–label coupling</b> (Tranco↔legitimate, PhishTank↔phishing) is "
            "documented as a standing external-validity threat: near-perfect lexical "
            "metrics must not be oversold as open-web phishing robustness.",
            sty["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            f"Master identity unchanged: <b>{MASTER_VERSION}</b>; rows={MASTER_ROWS}; "
            f"ratio ≈ {RATIO}; Catalog v{CATALOG_VERSION}; SHA-256 "
            f"<font size='7'>{MASTER_SHA}</font>.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Implement maintainable src/ml modules for Notebooks 06–09 and FastAPI reuse.",
                "Keep Notebook 06 as orchestration only (logic in src/ml).",
                "Train six default baselines on full train; evaluate validation only.",
                "Publish ranked metrics table and persist reports/baselines artefacts.",
                "Document imbalance / evaluation decisions (no SMOTE; validation-first).",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["src/ml/*", "ML package v1.0.0 (data, baselines, metrics, train_eval, viz, io)"],
                ["notebooks/urls/06_baseline_model_comparison.ipynb", "Executed baseline notebook"],
                ["scripts/generate_notebook_06_baseline_comparison.py", "Notebook generator"],
                ["reports/baselines/*", "Metrics, reports, ROC/PR/CM figures"],
                ["docs/report-figures/v07/*", "Milestone diagrams"],
                ["docs/Project_Report_v07.md/.pdf", "This report"],
            ],
            [2.55 * inch, 4.0 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Change"],
                ["requirements.txt", "XGBoost / LightGBM dependencies for baselines"],
                ["src/feature_engineering/*", "Not modified (frozen)"],
                ["datasets/ml/*", "Not regenerated (frozen since v06)"],
            ],
            [2.55 * inch, 4.0 * inch],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(Paragraph("5.1 src/ml architecture", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v07_ml_package_architecture.png",
            "Figure 2. src/ml package architecture and Notebook 06 consumption.",
            sty,
            aspect=0.58,
        )
    )
    story.append(Paragraph("5.2 Notebook 06 flow", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v07_notebook06_flow.png",
            "Figure 3. Notebook 06 orchestration flow (validation only).",
            sty,
            aspect=0.50,
        )
    )

    story.append(Paragraph("5.3 Validation ranking results", sty["H2Custom"]))
    story.append(
        styled_table(
            [
                ["Rank", "Model", "F1", "PR-AUC", "Train(s)", "FP", "FN"],
                ["1", "XGBoost", "0.999923", "1.000000", "2.05", "1", "0"],
                ["2", "LightGBM", "0.999923", "1.000000", "2.93", "1", "0"],
                ["3", "Random Forest", "0.999923", "1.000000", "27.19", "0", "1"],
                ["4", "MLP", "0.999847", "1.000000", "32.05", "2", "0"],
                ["5", "Decision Tree", "0.999847", "0.999702", "1.70", "1", "1"],
                ["6", "Logistic Regression", "0.999233", "0.999327", "1.61", "8", "2"],
            ],
            [0.55 * inch, 1.55 * inch, 0.95 * inch, 0.95 * inch, 0.85 * inch, 0.55 * inch, 0.55 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.extend(
        maybe_image(
            FIG / "v07_validation_f1_ranking.png",
            "Figure 4. Validation F1 ranking shown as shortfall from a perfect score.",
            sty,
            aspect=0.52,
        )
    )
    story.extend(
        maybe_image(
            FIG / "v07_training_time.png",
            "Figure 5. Training-time comparison on the full training set.",
            sty,
            aspect=0.50,
        )
    )
    story.extend(
        maybe_image(
            FIG / "v07_error_counts.png",
            "Figure 6. Absolute false-positive and false-negative counts on validation.",
            sty,
            aspect=0.52,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.extend(
        maybe_image(
            FIG / "v07_research_decisions.png",
            "Figure 7. Core research decisions on imbalance handling and evaluation protocol.",
            sty,
            aspect=0.55,
        )
    )
    story.append(
        bullets(
            [
                "Validation-first ranking; test reserved for Notebook 08.",
                "Default hyperparameters only in NB06; tuning deferred to NB07.",
                "No SMOTE/undersampling: imbalance treated as realistic prior; minority failure absent.",
                "Report F1/PR-AUC; do not oversell accuracy under ~93.9% majority baseline.",
            ],
            sty["BulletText"],
        )
    )

    story.append(
        Paragraph("6.1 Source–label coupling (critical validity threat)", sty["H2Custom"])
    )
    story.extend(
        maybe_image(
            FIG / "v07_source_label_coupling.png",
            "Figure 8. Source–label coupling: Tranco↔legitimate and PhishTank↔phishing "
            "by construction — a standing threat to external validity.",
            sty,
            aspect=0.58,
        )
    )
    story.append(
        Paragraph(
            "Although models never receive <b>source</b> as an input, lexical/domain/"
            "keyword features can still separate corpus styles that co-occur with source "
            "and therefore with label. Correct claim: strong separability under this "
            "frozen Catalog v2 + corpus construction. Incorrect claim: proven general "
            "phishing detector for open-web traffic. This limitation must be restated in "
            "Notebooks 07–08 and the dissertation limitations chapter.",
            sty["BodyJust"],
        )
    )
    story.append(
        styled_table(
            [
                ["Corpus source", "Assigned label", "Coupling"],
                ["Tranco top domains", "label = 0 (legitimate)", "source ≡ legitimate"],
                ["PhishTank verified URLs", "label = 1 (phishing)", "source ≡ phishing"],
            ],
            [2.3 * inch, 2.3 * inch, 1.95 * inch],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Metric ceiling softens pure algorithm ranking by F1 alone.",
                "F1 ties required deterministic secondary sort keys.",
                "Initial notebook discussion typo (assign vs loc) required re-execution.",
                "Pressure to apply SMOTE despite no empirical minority-class failure.",
                "Primary scientific challenge: source–label coupling threatens external validity of near-perfect scores.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Reusable src/ml package with validation-first defaults.",
                "Catalog v2 feature contract imported from frozen FE constants.",
                "Stable ranking protocol + full artefact provenance in metrics.json.",
                "Explicit no-SMOTE justification grounded in NB06 evidence.",
                "Source–label coupling elevated to a dedicated documented limitation (§6.1 + figure).",
                "Dissertation-ready milestone figures and baseline reports.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.extend(
        maybe_image(
            FIG / "v07_pipeline_status.png",
            "Figure 9. Pipeline phase status after milestone v07.",
            sty,
            aspect=0.52,
        )
    )
    story.append(
        Paragraph(
            "Additional experiment figures are stored under reports/baselines/ "
            "(ROC, PR, confusion matrices). The source–label coupling figure is "
            "retained under docs/report-figures/v07/ for dissertation reuse.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Notebook 07: tune XGBoost (LightGBM alternate) for stability/efficiency, not vanity metrics.",
                "Optional: short class-weight ablation; validation threshold study.",
                "Notebook 08: single test evaluation + SHAP + mandatory source–label coupling limitations.",
                "Carry-forward rule: every future milestone citing NB06+ metrics must restate coupling.",
                "Notebook 09: adaptive learning protocols.",
                "Issue Project Report v08 after tuning.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Location", "Milestone"],
                ["v02", "docs/Project_Report_v02.pdf", "Dataset Study"],
                ["v03", "docs/Project_Report_v03.pdf", "Preprocessing + master"],
                ["v04", "docs/Project_Report_v04.pdf", "EDA + Catalog v2 + FE Design"],
                ["v05", "docs/Project_Report_v05.pdf", "FE package freeze"],
                ["v06", "docs/Project_Report_v06.pdf", "NB04 matrix + NB05 splits"],
                ["v07", "docs/Project_Report_v07.pdf", "src/ml + NB06 baselines (this)"],
            ],
            [0.8 * inch, 2.4 * inch, 3.35 * inch],
        )
    )

    story.append(Paragraph("12. Images (separate PNG assets)", sty["H1Custom"]))
    story.append(
        Paragraph(
            "All newly generated milestone diagrams for this report are stored under "
            "<b>docs/report-figures/v07/</b>. Prior figures (v04–v06) and baseline "
            "experiment plots under <b>reports/baselines/</b> are retained.",
            sty["BodyJust"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<i>Generated for the Adaptive Phishing Detection Framework final-year "
            "research project. Previous reports are retained and not overwritten.</i>",
            sty["Caption"],
        )
    )

    doc.build(story)
    print(f"Wrote {OUT_PDF}")


def main() -> None:
    md = build_markdown()
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"Wrote {OUT_MD}")
    build_pdf()


if __name__ == "__main__":
    main()
