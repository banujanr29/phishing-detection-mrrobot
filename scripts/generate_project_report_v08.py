"""Generate docs/Project_Report_v08.md and .pdf — Notebook 07 tuning milestone."""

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
FIG = DOCS / "report-figures" / "v08"
OUT_PDF = DOCS / "Project_Report_v08.pdf"
OUT_MD = DOCS / "Project_Report_v08.md"

DOCS.mkdir(parents=True, exist_ok=True)

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v08"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "Notebook 07 Hyperparameter Tuning & Model Selection "
    "(LightGBM Champion + Limitations Freeze)"
)

MASTER_ROWS = "1,064,586"
PHISH_ROWS = "65,210"
TRANCO_ROWS = "999,376"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"
RATIO = "15.326 : 1"
MASTER_VERSION = "url_master_v1.0.0"
CATALOG_VERSION = "2.0.0"
TRAIN_N = "850,868"
VAL_N = "106,359"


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

This milestone completes **Notebook 07 — Hyperparameter Tuning and Model Selection** on the frozen Catalog v{CATALOG_VERSION} feature set and frozen ML splits from Project Report v07 / Notebook 06.

Work completed since Project Report v07:

1. **`src/ml/tuning.py`:** Reusable RandomizedSearchCV protocol, search spaces, baseline-vs-tuned comparison, and champion selection helpers.
2. **Notebook 07 (orchestration only):** Tuned **XGBoost**, **LightGBM**, and **Logistic Regression** on the full training set (`n = {TRAIN_N}`); scored each tuned model **once on validation**; never used the test set.
3. **Explicit model inclusion/exclusion rationale documented** (why some NB06 algorithms were tuned and others were not).
4. **Champion selected:** **LightGBM** (validation F1 = **1.000000**, PR-AUC = **1.000000**, refit train ≈ 2.29 s).
5. **Artefacts persisted:** `reports/tuning/*` and deployment bundle `models/tuned/LightGBM/model_bundle.joblib`.
6. **Research honesty retained:** metric gains vs NB06 baselines are **tiny**; near-ceiling performance and **source–label coupling** remain first-class limitations.
7. **No SMOTE / no rebalancing / no feature changes / no split regeneration.**

**Master identity unchanged:** `{MASTER_VERSION}`; rows={MASTER_ROWS}; phishing={PHISH_ROWS}; benign={TRANCO_ROWS}; ratio ≈ {RATIO}; SHA-256 `{MASTER_SHA}`.

**Phase status:** Tuning + champion selection **complete** (validation-only). Next phase is Notebook 08 — frozen **test** evaluation and explainability.

**Standing limitations (must carry forward):** source–label coupling; metric ceiling; construct validity of lexical separability; tuning does not solve distribution shift (deferred to adaptive learning).

---

## 2. Objectives Completed

1. Implement reusable tuning logic in `src/ml` (not in the notebook).
2. Restrict tuning to scientifically justified candidates from Notebook 06.
3. Run RandomizedSearchCV on **train only** (`cv=3`, `n_iter=25`, `scoring=f1`, `random_state=42`).
4. Evaluate each tuned model once on **validation**; report Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, CV F1, and runtime.
5. Compare tuned results to **frozen** Notebook 06 baselines without retraining baselines.
6. Select a deployment champion with an explicit priority protocol.
7. Persist the champion via `save_model_bundle` (model + scaler if any + feature names + metadata).
8. Document why models were selected/excluded, problems encountered, and research limitations.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/tuning.py` | Search spaces, RandomizedSearchCV, comparison, champion selection |
| `notebooks/urls/07_hyperparameter_tuning.ipynb` | Executed tuning notebook (orchestration) |
| `scripts/generate_notebook_07_hyperparameter_tuning.py` | Notebook generator |
| `reports/tuning/metrics.csv` | Tuned validation metrics + search timings |
| `reports/tuning/metrics.json` | Nested results + experiment provenance |
| `reports/tuning/best_params.json` | Best hyperparameters per model |
| `reports/tuning/baseline_vs_tuned.csv` | Frozen NB06 vs tuned deltas |
| `reports/tuning/classification_reports/*.json` | Per-model validation reports |
| `models/tuned/LightGBM/model_bundle.joblib` | Champion inference bundle |
| `models/tuned/LightGBM/model_bundle.json` | Human-readable bundle sidecar |
| `docs/report-figures/v08/*.png` | Milestone diagrams |
| `docs/Project_Report_v08.md` / `.pdf` | This report |
| `scripts/generate_project_report_v08*.py` | Figure + PDF generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/ml/constants.py` | Added `TUNED_MODEL_DIR`, `TUNING_CV_FOLDS`, `TUNING_N_ITER`, `TUNING_N_JOBS`, `TUNING_SCORING` |
| `src/ml/io.py` | Added `ensure_tuning_report_dirs`, `save_tuning_experiment` |
| `src/ml/__init__.py` | Exported tuning APIs and new constants |
| `src/feature_engineering/*` | **Not modified** (frozen) |
| `datasets/ml/*` | **Not regenerated** (frozen) |
| Feature Catalog / FE Design | **Not redefined** |

Prior reports (`Project_Report_v02`–`v07`) are retained and not overwritten.

---

## 5. Technical Implementation

### 5.1 Why models were selected for tuning

Notebook 06 compared six defaults. Notebook 07 deliberately tuned only three.

| Model | Tuned? | Why |
|-------|--------|-----|
| **XGBoost** | Yes (primary candidate entering NB07) | Best/near-best NB06 F1; fast; strong tabular default; deployment-ready family |
| **LightGBM** | Yes (primary alternate) | Tied/near-tied with XGBoost on NB06 F1; fast histogram boosting; efficient on large `n` |
| **Logistic Regression** | Yes (interpretable reference) | Linear baseline for explainability contrast; scale-sensitive path already supported in `train_eval` |
| **Random Forest** | **No** | Near-tied F1 in NB06 but ~10× slower than boosters; low incremental scientific value under ceiling metrics |
| **Decision Tree** | **No** | Dominated by ensembles; redundant search cost |
| **MLP** | **No** | Slowest NB06 baseline; harder fair search; unnecessary under saturated validation metrics |

**Principle:** under near-ceiling baselines, expand search only for families with the best evidence-to-cost ratio. Tuning every algorithm would inflate compute without strengthening the dissertation claim.

### 5.2 Tuning algorithm

```text
Frozen train.csv
   ↓
RandomizedSearchCV (cv=3, scoring=f1, n_iter=25, random_state=42)
   • XGBoost / LightGBM: raw features
   • Logistic Regression: StandardScaler + clf Pipeline inside CV
   ↓
Best params → fresh estimator via baselines factories
   ↓
run_model(..., evaluate_splits=("validation",))
   ↓
Compare to reports/baselines/metrics.csv
   ↓
select_champion(F1 → PR-AUC → train time → deployment preference)
   ↓
save_model_bundle → models/tuned/<Champion>/
```

### 5.3 Production validation outcomes

| Model | Best CV F1 | Val F1 | Val PR-AUC | Search (s) | Refit train (s) |
|-------|------------|--------|------------|------------|-----------------|
| **LightGBM (champion)** | 0.999933 | **1.000000** | **1.000000** | 200.5 | 2.29 |
| XGBoost | 0.999904 | 0.999923 | 1.000000 | 198.5 | 8.61 |
| Logistic Regression | 0.999568 | 0.999693 | 0.999630 | 27.7 | 1.55 |

### 5.4 Baseline vs tuned deltas (frozen NB06)

| Model | Baseline F1 | Tuned F1 | F1 Δ | Baseline PR-AUC | Tuned PR-AUC | PR-AUC Δ |
|-------|-------------|----------|------|-----------------|--------------|----------|
| LightGBM | 0.999923 | 1.000000 | +7.7e-5 | ≈1.000 | 1.000 | ≈0 |
| XGBoost | 0.999923 | 0.999923 | ≈0 | 1.000 | ≈1.000 | ≈0 |
| Logistic Regression | 0.999233 | 0.999693 | +4.6e-4 | 0.999327 | 0.999630 | +3.0e-4 |

**Interpretation:** improvements are scientifically small. Notebook 07 succeeds as a **protocol milestone**, not as a large accuracy breakthrough.

### 5.5 Champion best hyperparameters (LightGBM)

`subsample_freq=1`, `subsample=0.9`, `reg_lambda=0.0`, `num_leaves=15`, `n_estimators=100`, `min_child_samples=20`, `learning_rate=0.2`, `colsample_bytree=0.7` (`random_state=42`).

---

## 6. Research Decisions

1. **Tune three models only** — evidence-to-cost filtering from NB06.
2. **RandomizedSearchCV, not GridSearchCV** — broader coverage at fixed budget (`n_iter=25`).
3. **CV on train; final comparison on validation** — preserves the frozen hold-out design; test reserved for NB08.
4. **Optimise CV F1; also report PR-AUC** — imbalance-aware reporting under ~{RATIO} prior.
5. **No SMOTE / no class-weight mainline** — NB06 already showed no minority-class collapse; resampling remains unjustified as remediation.
6. **Champion protocol:** validation F1 → PR-AUC → training time → deployment preference (XGBoost preferred only on exact ties; LightGBM won on F1).
7. **Persist with existing `ModelBundle` API** — no bespoke pickle format.
8. **Source–label coupling remains a standing limitation** — tuning does not remove construction bias.

### 6.1 Source–label coupling (critical validity threat)

| Corpus source | Assigned label | Coupling |
|---------------|----------------|----------|
| Tranco top-domain list | `label = 0` | source ≡ legitimate by construction |
| PhishTank verified URLs | `label = 1` | source ≡ phishing by construction |

Models never receive `source` as an input, but lexical/domain/keyword features can still separate corpus styles that co-occur with label. Perfect validation F1 after tuning must **not** be claimed as open-web phishing robustness.

---

## 7. Challenges Encountered

1. **Metric ceiling:** NB06 defaults already saturated validation F1/PR-AUC; tuning could not produce large honest gains.
2. **Model-selection ambiguity entering NB07:** XGBoost/LightGBM/RF were nearly tied; required an explicit inclusion/exclusion rationale rather than tuning all six.
3. **Compute cost:** full-train RandomizedSearchCV (`n_iter=25`, `cv=3`) costs ~200 s per booster family.
4. **Import bug on first NB07 execute:** `TUNING_MODEL_ORDER` was incorrectly imported from `constants` (it lives in `tuning`); fixed and re-executed.
5. **Windows joblib/loky cleanup warnings:** resource-tracker `KeyError` noise after parallel search; notebook still completed (`exit_code=0` on successful re-run).
6. **LightGBM subsample warning risk:** search space includes `subsample < 1`; mitigated by including `subsample_freq=1`.
7. **External-validity risk (primary scientific challenge):** source–label coupling can inflate lexical separability independently of algorithm choice or tuning quality.
8. **Dissertation narrative risk:** overselling F1 = 1.0 would invite examiner criticism; must frame gains as protocol confirmation.

---

## 8. Solutions Implemented

1. Built `src/ml/tuning.py` with a fixed, documented search protocol and selection API.
2. Restricted the tuning set to XGBoost / LightGBM / Logistic Regression with written exclusion justifications for RF / DT / MLP.
3. Used Pipeline scaling inside CV for Logistic Regression; final validation via `run_model` for package consistency.
4. Compared against frozen `reports/baselines/metrics.csv` (no baseline retrain).
5. Selected LightGBM by validation F1 and persisted `ModelBundle` under `models/tuned/`.
6. Fixed the import-path defect and re-ran the full production notebook.
7. Documented ceiling effects, coupling, and adaptive-learning forward path in Notebook 07 discussion and this report.
8. Generated dissertation-ready figures emphasising selection rationale and limitations (readable labels, non-cluttered layouts).

---

## 9. Screenshots / Diagrams

Milestone diagrams (`docs/report-figures/v08/`):

- `v08_progress_timeline.png`
- `v08_model_selection_rationale.png`
- `v08_tuning_protocol_flow.png`
- `v08_baseline_vs_tuned_f1.png`
- `v08_search_runtime.png`
- `v08_champion_selection.png`
- `v08_limitations_and_problems.png`
- `v08_pipeline_status.png`
- `v08_source_label_coupling.png`

Experiment artefacts (`reports/tuning/`, `models/tuned/`) are retained as scientific evidence.

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. Implement **Notebook 08 — Final Evaluation & Explainability** on the **frozen test set once**.
2. Mandatory NB08 subsection: source–label coupling + ceiling-effect limitations.
3. Run SHAP / error analysis on the LightGBM champion bundle.
4. Do **not** retune using test metrics.
5. Prepare adaptive-learning design (Notebook 09) as the pathway beyond initial-distribution dependence.
6. Optionally add a short class-weight sensitivity ablation (not required for remediation).
7. Issue Project Report v09 after Notebook 08 completes.
8. **Carry-forward rule:** every future milestone citing NB06/NB07 metrics must restate source–label coupling.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v02 | `docs/Project_Report_v02.pdf` | Dataset Study |
| v03 | `docs/Project_Report_v03.pdf` | Preprocessing + master |
| v04 | `docs/Project_Report_v04.pdf` | EDA + Catalog v2 + FE Design |
| v05 | `docs/Project_Report_v05.pdf` | FE package freeze |
| v06 | `docs/Project_Report_v06.pdf` | NB04 matrix + NB05 splits |
| v07 | `docs/Project_Report_v07.pdf` | `src/ml` + NB06 baselines |
| **v08** | `docs/Project_Report_v08.pdf` (this document) | NB07 tuning + LightGBM champion + limitations |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v08/`

Prior figures under `docs/report-figures/v04/`–`v07/` are retained.  
Tuning evidence under `reports/tuning/` and the champion bundle under `models/tuned/` are retained.

---

*Generated for the Adaptive Phishing Detection Framework final-year research project. Previous reports are retained and not overwritten. Suitable for dissertation methodology / results / limitations chapters.*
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
    story.append(Spacer(1, 6))
    story.extend(
        maybe_image(
            FIG / "v08_progress_timeline.png",
            "Figure 1. Research progress timeline highlighting the v08 (Notebook 07) milestone.",
            sty,
            aspect=0.45,
        )
    )

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This milestone completes <b>Notebook 07 — Hyperparameter Tuning</b>. "
            "XGBoost, LightGBM, and Logistic Regression were tuned with RandomizedSearchCV "
            f"on the full training set (n = {TRAIN_N}) and scored once on validation "
            f"(n = {VAL_N}). <b>LightGBM</b> was selected as champion (validation F1 = 1.000000). "
            "Metric gains versus Notebook 06 baselines are tiny. Source–label coupling and "
            "metric-ceiling limitations remain first-class research risks. The test set was not used.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Implement reusable src/ml tuning APIs and orchestration-only Notebook 07.",
                "Tune only scientifically justified candidates; document exclusions.",
                "Compare against frozen NB06 baselines; select and persist a ModelBundle champion.",
                "Document problems, limitations, and carry-forward validity threats.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["src/ml/tuning.py", "RandomizedSearchCV protocol + selection helpers"],
                ["notebooks/urls/07_hyperparameter_tuning.ipynb", "Executed tuning notebook"],
                ["reports/tuning/*", "Metrics, params, baseline-vs-tuned comparison"],
                ["models/tuned/LightGBM/*", "Champion ModelBundle"],
                ["docs/report-figures/v08/*", "Milestone diagrams"],
                ["docs/Project_Report_v08.md/.pdf", "This report"],
            ],
            [2.6 * inch, 3.95 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Change"],
                ["src/ml/constants.py", "Tuning defaults + TUNED_MODEL_DIR"],
                ["src/ml/io.py", "save_tuning_experiment helpers"],
                ["src/ml/__init__.py", "Export tuning API"],
                ["FE package / datasets/ml", "Unchanged (frozen)"],
            ],
            [2.6 * inch, 3.95 * inch],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(Paragraph("5.1 Why models were tuned vs excluded", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v08_model_selection_rationale.png",
            "Figure 2. Inclusion/exclusion rationale for Notebook 07 tuning candidates.",
            sty,
            aspect=0.58,
        )
    )
    story.append(
        Paragraph(
            "XGBoost and LightGBM were retained as the strongest/fastest NB06 families. "
            "Logistic Regression was retained as an interpretable linear reference. "
            "Random Forest, Decision Tree, and MLP were excluded to avoid redundant or "
            "expensive search under already near-ceiling validation metrics.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5.2 Tuning protocol", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v08_tuning_protocol_flow.png",
            "Figure 3. Train-only RandomizedSearchCV followed by one validation evaluation.",
            sty,
            aspect=0.50,
        )
    )

    story.append(Paragraph("5.3 Results", sty["H2Custom"]))
    story.append(
        styled_table(
            [
                ["Model", "CV F1", "Val F1", "PR-AUC", "Search(s)", "Refit(s)"],
                ["LightGBM (champ)", "0.999933", "1.000000", "1.000000", "200.5", "2.29"],
                ["XGBoost", "0.999904", "0.999923", "1.000000", "198.5", "8.61"],
                ["Logistic Regression", "0.999568", "0.999693", "0.999630", "27.7", "1.55"],
            ],
            [1.55 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 0.9 * inch, 0.85 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.extend(
        maybe_image(
            FIG / "v08_baseline_vs_tuned_f1.png",
            "Figure 4. Baseline vs tuned validation F1 shown as shortfall from a perfect score.",
            sty,
            aspect=0.52,
        )
    )
    story.extend(
        maybe_image(
            FIG / "v08_search_runtime.png",
            "Figure 5. RandomizedSearchCV wall-clock runtime by model.",
            sty,
            aspect=0.48,
        )
    )
    story.extend(
        maybe_image(
            FIG / "v08_champion_selection.png",
            "Figure 6. Champion selection protocol resulting in LightGBM.",
            sty,
            aspect=0.52,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Tune three models only (evidence-to-cost filtering from NB06).",
                "RandomizedSearchCV with modest n_iter; CV on train; validate once.",
                "No SMOTE/class-weight mainline; imbalance treated as realistic prior.",
                "Persist champion with existing ModelBundle API.",
            ],
            sty["BulletText"],
        )
    )
    story.append(Paragraph("6.1 Source–label coupling", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v08_source_label_coupling.png",
            "Figure 7. Source–label coupling remains a standing external-validity threat after tuning.",
            sty,
            aspect=0.50,
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.extend(
        maybe_image(
            FIG / "v08_limitations_and_problems.png",
            "Figure 8. Documented problems and limitations for dissertation honesty.",
            sty,
            aspect=0.58,
        )
    )
    story.append(
        bullets(
            [
                "Metric ceiling limited honest F1/PR-AUC gains.",
                "Near-ties among boosters/RF required explicit exclusion rationale.",
                "Full-train search is computationally expensive (~200 s/booster).",
                "First execute failed on TUNING_MODEL_ORDER import path; fixed and re-run.",
                "Windows joblib cleanup warnings observed after parallel search.",
                "Primary scientific risk: source–label coupling / construct validity.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Reusable tuning module + orchestration notebook.",
                "Documented inclusion/exclusion and selection protocol.",
                "Frozen baseline comparison; champion ModelBundle persisted.",
                "Limitations elevated into dedicated figures and report sections.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.extend(
        maybe_image(
            FIG / "v08_pipeline_status.png",
            "Figure 9. Pipeline phase status after milestone v08.",
            sty,
            aspect=0.50,
        )
    )

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Notebook 08: single frozen test evaluation + SHAP + mandatory coupling limitations.",
                "Do not retune on test metrics.",
                "Notebook 09: adaptive learning beyond the initial training distribution.",
                "Issue Project Report v09 after NB08.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Location", "Milestone"],
                ["v06", "docs/Project_Report_v06.pdf", "NB04 matrix + NB05 splits"],
                ["v07", "docs/Project_Report_v07.pdf", "src/ml + NB06 baselines"],
                ["v08", "docs/Project_Report_v08.pdf", "NB07 tuning + LightGBM champion (this)"],
            ],
            [0.8 * inch, 2.4 * inch, 3.35 * inch],
        )
    )

    story.append(Paragraph("12. Images (separate PNG assets)", sty["H1Custom"]))
    story.append(
        Paragraph(
            "All newly generated milestone diagrams are stored under "
            "<b>docs/report-figures/v08/</b>. Prior figures (v04–v07) and tuning "
            "artefacts under <b>reports/tuning/</b> / <b>models/tuned/</b> are retained.",
            sty["BodyJust"],
        )
    )
    story.append(Spacer(1, 8))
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
