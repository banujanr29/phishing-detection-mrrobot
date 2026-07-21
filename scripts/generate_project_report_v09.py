"""Generate docs/Project_Report_v09.md and .pdf — Notebook 08 final evaluation."""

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
FIG = DOCS / "report-figures" / "v09"
OUT_PDF = DOCS / "Project_Report_v09.pdf"
OUT_MD = DOCS / "Project_Report_v09.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v09"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "Notebook 08 Final Test Evaluation & Explainability (Static Pipeline Closure)"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"


def styles():
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(name="CoverTitle", parent=base["Title"], fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=10))
    base.add(ParagraphStyle(name="CoverSub", parent=base["Normal"], fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=5))
    base.add(ParagraphStyle(name="H1Custom", parent=base["Heading1"], fontSize=13, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1f3333")))
    base.add(ParagraphStyle(name="H2Custom", parent=base["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2F4F4F")))
    base.add(ParagraphStyle(name="BodyJust", parent=base["Normal"], fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=7))
    base.add(ParagraphStyle(name="BulletText", parent=base["Normal"], fontSize=9.5, leading=12))
    base.add(ParagraphStyle(name="Caption", parent=base["Normal"], fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#444444"), spaceAfter=10))
    base.add(ParagraphStyle(name="SmallCell", parent=base["Normal"], fontSize=7.5, leading=9.5))
    return base


def bullets(items, style):
    return ListFlowable(
        [ListItem(Paragraph(i, style), leftIndent=12, bulletColor=colors.HexColor("#2F4F4F")) for i in items],
        bulletType="bullet",
        start="•",
    )


def styled_table(rows, col_widths):
    sty = styles()
    wrapped = []
    for r_i, row in enumerate(rows):
        wrapped.append([Paragraph(f"<b>{c}</b>" if r_i == 0 else str(c), sty["SmallCell"]) for c in row])
    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.Color(0.93, 0.95, 0.95)]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def maybe_image(path, caption, sty, width=6.1 * inch, aspect=0.5):
    if not path.exists():
        return [Paragraph(f"<i>[Missing figure: {path.name}]</i>", sty["Caption"])]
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

This milestone closes the **static** supervised URL phishing pipeline.

Work completed since Project Report v08:

1. Implemented `src/ml/evaluation.py` and `src/ml/explainability.py` for reusable Notebook 08 logic.
2. Executed **Notebook 08** — loaded frozen LightGBM `ModelBundle`, evaluated **once** on `datasets/ml/test.csv` (n = 106,359).
3. **Test metrics:** Accuracy = Precision = Recall = F1 = ROC-AUC = PR-AUC = **1.000000** (FP = 0, FN = 0).
4. Generated confusion matrix, ROC, PR curves, SHAP summary/bar/waterfall/dependence plots.
5. Validated deployment reload parity for the champion bundle.
6. Documented near-ceiling performance, **source–label coupling**, and the transition to Notebook 09 adaptive learning.
7. Persisted artefacts under `reports/evaluation/`.

**Master identity unchanged** (SHA-256 `{MASTER_SHA}`).

**Phase status:** Static pipeline **closed**. Next: Notebook 09 — Adaptive Learning.

---

## 2. Objectives Completed

1. Evaluate the Notebook 07 champion once on the reserved test set (no retrain/tune/select).
2. Report full metric suite including PR-AUC.
3. Produce error analysis and SHAP explainability artefacts.
4. Validate ModelBundle reload inference parity.
5. State limitations and adaptive-learning motivation for the dissertation.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/evaluation.py` | Bundle validation, one-shot evaluation, error analysis, reload parity |
| `src/ml/explainability.py` | TreeSHAP helpers and figure builders |
| `notebooks/urls/08_final_evaluation_explainability.ipynb` | Executed NB08 |
| `scripts/generate_notebook_08_final_evaluation.py` | Notebook generator |
| `reports/evaluation/*` | Metrics, plots, SHAP, error analysis, evaluation_report.md |
| `docs/report-figures/v09/*` | Milestone diagrams |
| `docs/Project_Report_v09.md` / `.pdf` | This report |
| `scripts/generate_project_report_v09*.py` | Report generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/ml/io.py` | `save_evaluation_experiment`, `ensure_evaluation_report_dirs` |
| `src/ml/__init__.py` | Export evaluation/explainability APIs |
| `requirements.txt` | Added `shap==0.52.0`; numpy pin updated for SHAP compatibility |
| FE package / datasets / NB01–07 | **Not modified** |

---

## 5. Technical Implementation

### 5.1 Protocol

```text
ModelBundle (LightGBM)
        ↓
validate feature contract
        ↓
predict once on frozen test
        ↓
metrics + CM/ROC/PR + error table
        ↓
SHAP on stratified test sample (n=1500)
        ↓
reload parity check
        ↓
reports/evaluation/*
```

### 5.2 Final test results

| Metric | Value |
|--------|------:|
| Accuracy | 1.000000 |
| Precision | 1.000000 |
| Recall | 1.000000 |
| F1 | 1.000000 |
| ROC-AUC | 1.000000 |
| PR-AUC | 1.000000 |
| FP / FN | 0 / 0 |

### 5.3 Explainability findings

Top SHAP features (mean |impact| on the explanation sample): **url_length**, **alpha_ratio**, **domain_length**, then structural/keyword signals. This aligns with known phishing URL heuristics and confirms the model uses Catalog v2 features (not `url`/`source` identity leakage).

### 5.4 Error analysis

No false positives or false negatives on the frozen test set. The absence of mistakes is scientifically notable but must be interpreted under source–label coupling rather than as open-web invulnerability.

---

## 6. Research Decisions

1. Test evaluated exactly once; no selection/tuning on test.
2. SHAP computed on a stratified sample for tractability; waterfalls from confident correct examples.
3. Limitations elevated as first-class dissertation content.
4. Adaptive learning deferred exclusively to Notebook 09.

---

## 7. Challenges Encountered

1. Perfect test metrics leave little classical error-case material — discussion must shift to validity threats.
2. Nested triple-quote bug in the notebook generator (fixed before successful execute).
3. SHAP/numpy dependency alignment required installing `shap` and adjusting the numpy pin.
4. External validity remains dominated by source–label coupling, not by residual test error.

---

## 8. Solutions Implemented

1. Modular evaluation/explainability package APIs + orchestration notebook.
2. Full artefact export under `reports/evaluation/`.
3. Explicit limitations + adaptive-learning transition narrative.
4. Milestone figures for dissertation inclusion.

---

## 9. Screenshots / Diagrams

`docs/report-figures/v09/`:

- `v09_progress_timeline.png`
- `v09_notebook08_flow.png`
- `v09_test_metrics.png`
- `v09_shap_top_features.png`
- `v09_limitations_transition.png`

Plus experiment plots under `reports/evaluation/`.

---

## 10. Next Development Tasks

1. Implement **Notebook 09 — Adaptive Learning** against this frozen static baseline.
2. Do not reopen test-set model selection.
3. Restate source–label coupling in every adaptive experiment report.
4. Proceed later to FastAPI/React using the validated ModelBundle.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v07 | src/ml + NB06 baselines |
| v08 | NB07 tuning + LightGBM champion |
| **v09** | NB08 test evaluation + SHAP + static closure (this) |

---

## 12. Images

New figures: `docs/report-figures/v09/`. Prior figures retained.

---

*Generated for the Adaptive Phishing Detection Framework. Previous reports are not overwritten.*
"""


def build_pdf():
    sty = styles()
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, leftMargin=0.7 * inch, rightMargin=0.7 * inch, topMargin=0.65 * inch, bottomMargin=0.65 * inch, title=f"Project Report {VERSION}", author="Banujan Ravishankar")
    story = []
    story.append(Paragraph(TITLE, sty["CoverTitle"]))
    story.append(Paragraph(f"Project Report {VERSION}", sty["CoverSub"]))
    story.append(Paragraph(MILESTONE, sty["CoverSub"]))
    story.append(Paragraph(f"Date: {REPORT_DATE} (UTC)", sty["CoverSub"]))
    story.append(Spacer(1, 6))
    story.extend(maybe_image(FIG / "v09_progress_timeline.png", "Figure 1. Progress timeline for milestone v09.", sty, aspect=0.44))
    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(Paragraph("Notebook 08 evaluates the frozen LightGBM champion once on the held-out test set, produces SHAP explanations, validates ModelBundle reload parity, and documents limitations that motivate adaptive learning. Test F1/PR-AUC = 1.000000 with zero FP/FN. Perfect scores remain subject to source–label coupling caveats.", sty["BodyJust"]))
    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(bullets(["One-shot test evaluation of the NB07 champion.", "SHAP explainability + error analysis artefacts.", "Deployment reload parity + limitations narrative."], sty["BulletText"]))
    story.append(Paragraph("3–4. Files", sty["H1Custom"]))
    story.append(styled_table([["Path", "Role"], ["src/ml/evaluation.py", "Test evaluation helpers"], ["src/ml/explainability.py", "SHAP helpers"], ["notebooks/urls/08_*.ipynb", "Executed NB08"], ["reports/evaluation/*", "Metrics, plots, SHAP, report"]], [2.5 * inch, 4.0 * inch]))
    story.append(PageBreak())
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.extend(maybe_image(FIG / "v09_notebook08_flow.png", "Figure 2. Notebook 08 orchestration flow.", sty, aspect=0.48))
    story.extend(maybe_image(FIG / "v09_test_metrics.png", "Figure 3. Frozen test metrics for the LightGBM champion.", sty, aspect=0.50))
    story.extend(maybe_image(FIG / "v09_shap_top_features.png", "Figure 4. Top SHAP features on the explanation sample.", sty, aspect=0.52))
    story.append(Paragraph("6–8. Decisions, Challenges, Solutions", sty["H1Custom"]))
    story.append(bullets(["No retrain/tune/select on test.", "SHAP on stratified sample; perfect test error set is empty.", "Generator quoting bug fixed; shap dependency added.", "Limitations elevated for dissertation honesty."], sty["BulletText"]))
    story.append(Paragraph("9. Limitations & Transition", sty["H1Custom"]))
    story.extend(maybe_image(FIG / "v09_limitations_transition.png", "Figure 5. Ceiling + coupling limitations motivating Notebook 09.", sty, aspect=0.55))
    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(bullets(["Notebook 09 Adaptive Learning against this frozen baseline.", "Do not reopen test selection.", "Later: FastAPI/React on ModelBundle."], sty["BulletText"]))
    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(styled_table([["Version", "Milestone"], ["v08", "NB07 tuning"], ["v09", "NB08 test + SHAP (this)"]], [1.0 * inch, 5.5 * inch]))
    story.append(Paragraph("12. Images", sty["H1Custom"]))
    story.append(Paragraph("Figures stored under <b>docs/report-figures/v09/</b>. Evaluation plots under <b>reports/evaluation/</b>.", sty["BodyJust"]))
    doc.build(story)
    print(f"Wrote {OUT_PDF}")


def main():
    OUT_MD.write_text(build_markdown(), encoding="utf-8")
    print(f"Wrote {OUT_MD}")
    build_pdf()


if __name__ == "__main__":
    main()
