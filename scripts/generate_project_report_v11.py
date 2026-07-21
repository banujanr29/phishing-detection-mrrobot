"""Generate docs/Project_Report_v11.md and .pdf — PhiUSIIL RCA & FE decision."""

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
FIG = DOCS / "report-figures" / "v11"
OUT_PDF = DOCS / "Project_Report_v11.pdf"
OUT_MD = DOCS / "Project_Report_v11.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v11"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "External PhiUSIIL Evaluation, Domain-Shift RCA, and FE Canonicalization Decision"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"


def styles():
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(name="CoverTitle", parent=base["Title"], fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=10))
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


def maybe_image(path, caption, sty, width=6.1 * inch, aspect=0.48):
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
**Branch:** `feature/url-adaptive-learning-pipeline-v2`  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone documents the **external-validity crisis** discovered when the frozen LightGBM champion (Notebook 08 ceiling ≈ 1.0) was scored on the unseen **PhiUSIIL** dataset, and the evidence-based decision to adopt **URL canonicalization as official Feature Engineering v2** before adaptive learning experiments.

Work completed since Project Report v10:

1. Inspected PhiUSIIL (`URL` + `label` only; vendor features ignored).
2. Ran a pre-adaptive baseline with Catalog v2 FE + champion `ModelBundle` (no retrain).
3. Performed root-cause analysis: **label polarity mismatch** + **lexical/domain shift**.
4. Validated whether shift is representation-driven via a shared **canonicalization** experiment (PSI/KS + corrected metrics).
5. Piloted live Tranco URL enrichment practicality (n=100).
6. Produced an architectural migration recommendation: FE-layer canonicalize; keep master/EDA; regenerate NB04→NB08; keep v1 as ablation.
7. Froze the repository state before implementing canonicalization.

**Master identity unchanged** (SHA-256 `{MASTER_SHA}`).  
**No official FE code change yet** — this report freezes the investigation and decision boundary.

**Phase status:** External evaluation + RCA complete; FE v2 canonicalization approved as next engineering milestone.

---

## 2. Objectives Completed

1. Establish a reproducible PhiUSIIL scoring path using only Catalog v2 features.
2. Quantify generalization failure vs Notebook 08.
3. Separate evaluation-contract bugs from genuine distribution shift.
4. Measure how much shift disappears under identical URL canonicalization.
5. Assess whether live Tranco enrichment is a practical alternative/complement.
6. Decide where canonicalization belongs architecturally (FE vs master vs experiment-only).
7. Document risks, invalidation scope, and a minimal-rework migration plan.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `notebooks/urls/00_phiusiil_dataset_inspection.ipynb` | PhiUSIIL dataset study |
| `scripts/inspect_phiusiil_dataset.py` | Automated PhiUSIIL inspection |
| `scripts/evaluate_phiusiil_baseline.py` | Pre-adaptive baseline inference |
| `scripts/root_cause_phiusiil_analysis.py` | Labels, FE parity, PSI/KS, FP, confidence |
| `scripts/validate_domain_shift.py` | Canonicalization experiment |
| `scripts/resolve_tranco_sample.py` | Live Tranco resolve pilot (n=100) |
| `reports/phiusiil_baseline/*` | Baseline metrics, predictions, figures |
| `reports/root_cause_analysis/*` | RCA tables + `root_cause_report.md` |
| `reports/domain_shift_validation/*` | Normalization PSI/KS + FP sample |
| `reports/tranco_url_resolution/*` | Resolve timings + runtime estimates |
| `docs/report-figures/v11/*` | Milestone diagrams |
| `docs/Project_Report_v11.md` / `.pdf` | This report |
| `scripts/generate_project_report_v11*.py` | Report generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| Official FE (`src/feature_engineering/*`) | **Not modified** (decision only; freeze before change) |
| Master dataset / NB01–NB08 training artefacts | **Not modified** |
| Adaptive package (`src/ml/adaptive/*`) | **Not modified** in this investigation |
| Champion LightGBM bundle | **Not retrained** |

Investigation was inference- and analysis-only relative to the frozen static pipeline.

---

## 5. Technical Implementation

### 5.1 Investigation workflow

Read-only scientific protocol:

1. Load champion `ModelBundle` (`models/tuned/LightGBM/model_bundle.joblib`).
2. Extract Catalog v2 Approved features via `extract_features_batch`.
3. Score PhiUSIIL; never use PhiUSIIL vendor HTML/URL features.
4. Diagnose labels, FE parity, distributions, confidence, and FP structure.
5. Re-extract after shared canonicalization; recompute PSI/KS and corrected metrics.
6. Pilot live HTTPS→HTTP resolve on 100 Tranco domains for practicality only.

### 5.2 PhiUSIIL baseline (published / naive polarity)

| Metric | PhiUSIIL | Notebook 08 test |
|--------|---------:|-----------------:|
| Accuracy | 0.572 | 1.000 |
| Precision | 0.572 | 1.000 |
| Recall | 1.000 | 1.000 |
| F1 | 0.728 | 1.000 |
| ROC-AUC | 0.477 | 1.000 |
| FP / FN | 100,932 / 0 | 0 / 0 |
| Pred-phishing rate | ≈ 0.9999 | — |

### 5.3 Finding A — Label polarity mismatch

| Convention | `0` | `1` |
|------------|-----|-----|
| Project (train) | Legitimate | Phishing |
| PhiUSIIL (UCI) | Phishing | Legitimate |

Remap: `y_project = 1 − label_phi`.  
Evidence: UCI documentation + qualitative URL checks.

After remap on **raw** URLs: Acc 0.428, ROC-AUC 0.523, FP 134,850, FN 13 — model still predicts nearly everything as phishing.

### 5.4 Finding B — Representation / lexical shift

Train vs PhiUSIIL structure (raw strings):

| Trait | Train | PhiUSIIL |
|-------|------:|---------:|
| Protocol | 6.1% | 100% |
| `www` | 0.3% | 74.9% |
| Subdomain marker | 14.8% | 94.1% |

Mean PSI (raw) = **0.348** (max **5.020** on `alpha_ratio`).

Canonicalization contract (shared): lowercase; strip scheme; strip leading `www.`; preserve host/path/query; drop explicit ports for FE parse safety.

| Aggregate | Raw | Canonical |
|-----------|----:|----------:|
| Mean PSI | 0.348 | **0.027** (−92.3%) |
| Max PSI | 5.020 | 0.322 |
| Corrected Acc | 0.428 | **0.709** |
| Corrected ROC-AUC | 0.523 | **0.840** |
| Pred-phishing rate | 0.9999 | **0.137** |
| FP / FN | 134,850 / 13 | **0 / 68,690** |
| Recall | ≈1.00 | **0.32** |

Residual PSI leader: **`domain_length` (0.322, SIGNIFICANT)**. KS still significant for 12/18 features.

### 5.5 Tranco live enrichment pilot

| Metric | Value |
|--------|------:|
| Sample | 100 (seed 42) |
| Wall-clock | 293.9 s |
| Mean / domain | 2.94 s |
| Success rate | 68% |
| Timeout / DNS | 7% / 11% |
| Full Tranco train sequential | ≈ 27 days |
| Full @ 50 workers (1.15× overhead) | ≈ 15 hours |
| Throughput @ 50 workers | ≈ 53k domains/hour |

Conclusion: useful as **optional offline cache**, not as blocking interactive preprocessing.

### 5.6 Algorithms / methods used

- Catalog v2 FE; champion LightGBM `predict_proba`
- PSI (`PSICalculator`) and KS (`KSTestCalculator`) from adaptive package (analysis reuse)
- Confusion / ROC metrics with polarity correction
- Latency-dominated parallel runtime extrapolation with 1.15× overhead

---

## 6. Research Decisions

1. **Do not silently mix PhiUSIIL vendor features** into Catalog scoring.
2. **Always report polarity-corrected PhiUSIIL metrics** for project claims.
3. Treat **representation mismatch as primary cause of the raw FP flood**.
4. Treat **residual host/lexical shift + poor phishing recall after canonicalize** as justification for adaptive learning **after** FE alignment.
5. **Canonicalization belongs in FE**, not in NB02 master rewriting (preserve protocol-preserving master science).
6. Keep **FE v1 artefacts as Baseline A ablation**; official next generation is **FE v2**.
7. **Live Tranco enrichment is deferred** as a separate offline experiment (incomplete, non-reproducible).
8. Freeze repository **before** implementing FE changes (`Freezing before canonicalization url feature`).

---

## 7. Challenges Encountered

1. Published baseline metrics were scientifically misleading under inverted PhiUSIIL polarity.
2. Near-universal phishing predictions with confidence ≈ 1.0 looked like model collapse / calibration failure before RCA.
3. High KS but low PSI on some features (e.g. `url_length`) due to equal-width binning with extreme outliers.
4. Canonical forms with `host:port` broke Catalog host parsing (`urlparse` scheme confusion).
5. After canonicalize, failure mode flipped from FP flood to large FN mass (recall 0.32).
6. Tranco enrichment success only 68%; full-set sequential cost ~27 days.
7. Risk of conflating deterministic canonicalize with non-reproducible live enrichment.
8. Adaptive orchestration takes precomputed features — will not auto-inherit FE changes unless callers update.

---

## 8. Solutions Implemented (investigation stage)

1. Documented and applied `y = 1 − label_phi` for corrected evaluation.
2. Verified FE parity (names/order/no scaler/0 NaNs) — ruled out FE bugs as primary cause.
3. Built shared canonicalize helper for the experiment; dropped ports to keep FE parseable.
4. Quantified PSI reduction and corrected confusion shift with frozen model (no retrain).
5. Sampled 200 corrected raw FPs — 100% `https://www.…` homepage-style legitimate URLs.
6. Produced Tranco practicality estimates for sequential and 10/25/50 workers.
7. Architectural recommendation: official FE v2; regenerate NB04→NB08; adaptive after alignment.
8. Repository freeze commit before code migration.

---

## 9. Screenshots / Diagrams

See `docs/report-figures/v11/`:

- `v11_progress_timeline.png`
- `v11_investigation_workflow.png`
- `v11_label_polarity.png`
- `v11_metrics_comparison.png`
- `v11_format_and_psi.png`
- `v11_confusion_raw_vs_canonical.png`
- `v11_residual_psi_rank.png`
- `v11_tranco_practicality.png`
- `v11_migration_decision.png`

Supporting analysis figures also exist under `reports/root_cause_analysis/figures/` and `reports/phiusiil_baseline/figures/`.

---

## 10. Next Development Tasks

1. Implement `normalize_url` and call it from `extract_features_single`.
2. Bump feature matrix to `url_features_v2.csv` / FE version metadata.
3. Re-run **NB04 → NB05 → NB06 → NB07 → NB08**; version new champion as `fe_v2_canonical`.
4. Keep FE v1 + old champion archived as Baseline A ablation.
5. Re-evaluate PhiUSIIL with polarity remap + FE v2.
6. Only then bootstrap adaptive deployed `v1.0` from the **v2** champion.
7. Optional later: offline Tranco enrichment pilot (10k–50k), not full-set blocker.
8. FastAPI/React remain after FE+adaptive alignment.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP; static pipeline closed |
| v10 | Adaptive backend foundation (modules, drift rule, orchestration, 105 tests) |
| **v11** | **PhiUSIIL external eval, RCA, canonicalization experiment, Tranco practicality, FE v2 decision** |

---

## 12. Image Assets

All milestone figures are stored as PNG files under `docs/report-figures/v11/` for dissertation inclusion. Text and numeric annotations are sized for readability.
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
    story = []

    story.append(Paragraph(TITLE, sty["CoverTitle"]))
    story.append(Paragraph(f"Project Report {VERSION}", sty["CoverSub"]))
    story.append(Paragraph(MILESTONE, sty["CoverSub"]))
    story.append(Paragraph(f"Date (UTC): {REPORT_DATE}", sty["CoverSub"]))
    story.append(Paragraph("Author: Banujan Ravishankar", sty["CoverSub"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(
        Paragraph(
            "External PhiUSIIL evaluation exposed a large generalization gap relative to the "
            "Notebook 08 ceiling. This milestone freezes the diagnostic evidence and the decision "
            "to adopt official Feature Engineering v2 URL canonicalization before adaptive experiments.",
            sty["BodyJust"],
        )
    )
    story.extend(maybe_image(FIG / "v11_progress_timeline.png", "Figure 1. Milestone progress timeline.", sty, aspect=0.42))

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Two evidence-supported causes explain the PhiUSIIL failure: (1) inverted label polarity "
            "relative to the project convention, and (2) URL representation mismatch (bare Tranco "
            "domains vs full <font face='Courier'>https://www.…</font> PhiUSIIL URLs). Shared "
            "canonicalization removed most feature PSI and the false-positive flood, but residual "
            "phishing recall remains poor — justifying adaptive learning after FE alignment.",
            sty["BodyJust"],
        )
    )
    story.append(
        bullets(
            [
                "No retrain and no official FE code change in this milestone (analysis + decision freeze).",
                "Master dataset SHA-256 unchanged.",
                "Next engineering step: FE v2 canonicalize, then regenerate NB04→NB08.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Reproducible PhiUSIIL Catalog-only baseline.",
                "Root-cause separation of label contract vs domain shift.",
                "Canonicalization PSI/KS validation.",
                "Tranco live-enrichment practicality pilot.",
                "Architectural migration recommendation with invalidation scope.",
            ],
            sty["BulletText"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["scripts/evaluate_phiusiil_baseline.py", "Pre-adaptive inference baseline"],
                ["scripts/root_cause_phiusiil_analysis.py", "RCA: labels, PSI/KS, FP, confidence"],
                ["scripts/validate_domain_shift.py", "Canonicalization experiment"],
                ["scripts/resolve_tranco_sample.py", "Live Tranco resolve pilot"],
                ["reports/phiusiil_baseline/*", "Baseline metrics and predictions"],
                ["reports/root_cause_analysis/*", "RCA artefacts"],
                ["reports/domain_shift_validation/*", "Normalization evidence"],
                ["reports/tranco_url_resolution/*", "Enrichment practicality"],
                ["docs/report-figures/v11/*", "Milestone figures"],
            ],
            [3.2 * inch, 3.4 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Official FE, master dataset, adaptive package, and champion model were "
            "<b>not modified</b> during this investigation. The milestone freezes diagnostics "
            "before the FE v2 implementation.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.extend(maybe_image(FIG / "v11_investigation_workflow.png", "Figure 2. Investigation workflow.", sty, aspect=0.62))

    story.append(Paragraph("5.1 Label polarity", sty["H2Custom"]))
    story.extend(maybe_image(FIG / "v11_label_polarity.png", "Figure 3. Label polarity mismatch.", sty, aspect=0.46))
    story.append(
        styled_table(
            [
                ["Convention", "0", "1"],
                ["Project / training", "Legitimate", "Phishing"],
                ["PhiUSIIL (UCI)", "Phishing", "Legitimate"],
            ],
            [2.4 * inch, 2.1 * inch, 2.1 * inch],
        )
    )

    story.append(Paragraph("5.2 Metrics under corrected polarity", sty["H2Custom"]))
    story.extend(maybe_image(FIG / "v11_metrics_comparison.png", "Figure 4. Metric panels (naive / corrected / canonical).", sty, aspect=0.38))
    story.append(
        styled_table(
            [
                ["Condition", "Acc", "ROC-AUC", "FP", "FN", "Recall"],
                ["Raw + corrected", "0.428", "0.523", "134,850", "13", "≈1.00"],
                ["Canonical + corrected", "0.709", "0.840", "0", "68,690", "0.32"],
            ],
            [1.9 * inch, 0.9 * inch, 1.0 * inch, 1.0 * inch, 0.9 * inch, 0.9 * inch],
        )
    )
    story.extend(maybe_image(FIG / "v11_confusion_raw_vs_canonical.png", "Figure 5. Corrected confusion mass shift.", sty, aspect=0.42))

    story.append(PageBreak())
    story.append(Paragraph("5.3 Representation mismatch and PSI", sty["H2Custom"]))
    story.extend(maybe_image(FIG / "v11_format_and_psi.png", "Figure 6. URL format gaps and PSI reduction.", sty, aspect=0.40))
    story.extend(maybe_image(FIG / "v11_residual_psi_rank.png", "Figure 7. Residual PSI ranks after canonicalize.", sty, aspect=0.48))
    story.append(
        Paragraph(
            "Mean PSI fell from 0.348 to 0.027 (−92.3%). Residual significant PSI remains on "
            "<font face='Courier'>domain_length</font> (0.322). Canonicalization eliminates the "
            "FP flood but leaves a large phishing false-negative mass.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5.4 Tranco enrichment practicality", sty["H2Custom"]))
    story.extend(maybe_image(FIG / "v11_tranco_practicality.png", "Figure 8. Tranco live-resolve pilot outcomes and runtime estimates.", sty, aspect=0.40))
    story.append(
        Paragraph(
            "Success rate 68%, mean 2.94 s/domain. Full Tranco train ≈ 27 days sequential or "
            "≈ 15 hours with 50 workers (1.15× overhead). Suitable only as cached offline enrichment.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.extend(maybe_image(FIG / "v11_migration_decision.png", "Figure 9. Migration decision summary.", sty, aspect=0.55))
    story.append(
        bullets(
            [
                "Official FE v2 canonicalization (not master rewrite; not experiment-only).",
                "Preserve master/EDA; regenerate NB04→NB08; archive FE v1 as ablation.",
                "Adaptive after FE alignment; refresh PSI baselines from v2 train features.",
                "Defer live Tranco enrichment as optional offline work.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Inverted PhiUSIIL polarity made published metrics misleading.",
                "Confidence≈1.0 phishing predictions looked like collapse before RCA.",
                "KS/PSI disagreement on heavy-tailed features under equal-width bins.",
                "Canonical <font face='Courier'>host:port</font> broke FE host parsing.",
                "Canonicalize flipped FP flood into large FN / low recall.",
                "Live enrichment incomplete (68%) and expensive at full Tranco scale.",
                "Adaptive takes precomputed features and will not auto-canonicalize.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Polarity remap protocol for all PhiUSIIL claims.",
                "FE parity checks ruled out feature-order/scaling bugs.",
                "Shared canonicalize experiment with port-safe parsing.",
                "Quantitative PSI/KS and corrected confusion evidence.",
                "Tranco practicality estimates for sequential and parallel plans.",
                "Freeze-before-change commit boundary for FE v2 migration.",
            ],
            sty["BulletText"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.append(Paragraph("All figures are listed in Section 12 and stored under docs/report-figures/v11/.", sty["BodyJust"]))

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Implement normalize_url in FE and wire into extract_features_single.",
                "Export url_features_v2.csv; regenerate datasets/ml splits.",
                "Re-run NB06–NB08; tag champion fe_v2_canonical.",
                "Re-evaluate PhiUSIIL under FE v2 + polarity remap.",
                "Bootstrap adaptive deployment from v2 champion only.",
                "Optional: 10k–50k Tranco enrichment pilot later.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Milestone"],
                ["v09", "Static pipeline closed (NB08 + SHAP)"],
                ["v10", "Adaptive backend foundation"],
                ["v11", "PhiUSIIL RCA + canonicalize decision"],
            ],
            [1.2 * inch, 5.4 * inch],
        )
    )

    story.append(Paragraph("12. Image Assets", sty["H1Custom"]))
    story.append(
        Paragraph(
            "PNG assets under <font face='Courier'>docs/report-figures/v11/</font> are sized for "
            "clear numeric readability in dissertation inclusion.",
            sty["BodyJust"],
        )
    )

    doc.build(story)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(build_markdown(), encoding="utf-8")
    build_pdf()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
