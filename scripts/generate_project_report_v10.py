"""Generate docs/Project_Report_v10.md and .pdf — Adaptive Backend Foundation."""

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
FIG = DOCS / "report-figures" / "v10"
OUT_PDF = DOCS / "Project_Report_v10.pdf"
OUT_MD = DOCS / "Project_Report_v10.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v10"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "Adaptive Learning Backend Foundation (Modules + Orchestration)"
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
**Branch:** `feature/url-adaptive-learning-pipeline` (adaptive work in progress)  
**Author:** Banujan Ravishankar  

---

## 1. Executive Summary

This milestone delivers the **adaptive learning software foundation** for the Final Year Project, building directly on the closed static pipeline documented in Project Report v09.

Work completed since Project Report v09:

1. Created reusable package `src/ml/adaptive/` with eleven independent modules plus orchestration.
2. Implemented prediction logging, verification, adaptive dataset accumulation, and sliding-window memory.
3. Implemented domain-agnostic **PSI** and **KS** calculators and a **PerformanceMonitor**.
4. Implemented **DriftDetector** with a conjunctive decision rule (PSI ∧ KS ∧ performance drop).
5. Implemented **RetrainingEngine** (from-scratch LightGBM candidate training using project utilities).
6. Implemented **ModelComparator** (F1-primary promotion rule) and **VersionManager** (atomic promote + archive + baseline persistence).
7. Completed **AdaptiveLearningPipeline** orchestration (`process_prediction`, `verify_prediction`, `evaluate_adaptive_cycle`, `get_status`).
8. Added **105** adaptive unit/integration tests — all passing.
9. Explicitly deferred Notebook 09 research experiment, champion→deployed bootstrap, FastAPI, and React.

**Master identity unchanged** (SHA-256 `{MASTER_SHA}`).

**Phase status:** Adaptive **backend foundation complete**. Next: Notebook 09 adaptive experiment on real ML artefacts.

---

## 2. Objectives Completed

1. Design a clean adaptive architecture independent of notebooks.
2. Implement ingestion → verification → windowed memory.
3. Implement statistical drift signals (PSI, KS) without embedding them in the orchestrator.
4. Implement performance degradation detection for adaptive gating.
5. Implement candidate retraining, comparison, and versioned promotion.
6. Wire all modules through a single orchestration API.
7. Harden VersionManager metadata and atomic deployment semantics.
8. Prove correctness with an automated adaptive test suite.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/ml/adaptive/config.py` | Adaptive thresholds and artefact directories |
| `src/ml/adaptive/models.py` | `PredictionRecord`, `VersionMetadata` |
| `src/ml/adaptive/prediction_logger.py` | In-memory prediction event log |
| `src/ml/adaptive/verification.py` | Simulated / ground-truth verification |
| `src/ml/adaptive/adaptive_dataset.py` | Verified-sample store (deduped) |
| `src/ml/adaptive/sliding_window.py` | Fixed recent window (`deque`) |
| `src/ml/adaptive/psi.py` | Population Stability Index calculator |
| `src/ml/adaptive/ks_test.py` | Two-sample KS calculator |
| `src/ml/adaptive/performance_monitor.py` | Accuracy/precision/recall/F1 + degradation check |
| `src/ml/adaptive/drift_detector.py` | Conjunctive drift decision orchestrator |
| `src/ml/adaptive/retraining_engine.py` | Candidate training (original + adaptive) |
| `src/ml/adaptive/model_comparator.py` | F1-based promotion comparison |
| `src/ml/adaptive/version_manager.py` | Deploy/archive/baseline/version registry |
| `src/ml/adaptive/adaptive_pipeline.py` | End-to-end orchestration facade |
| `src/ml/adaptive/__init__.py` | Public adaptive exports |
| `tests/ml/adaptive/*.py` | 105 adaptive tests |
| `docs/report-figures/v10/*` | Milestone diagrams |
| `docs/Project_Report_v10.md` / `.pdf` | This report |
| `scripts/generate_project_report_v10*.py` | Report generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| Existing NB01–08 / frozen `src/ml` training-eval core | **Not modified** for adaptive business logic |
| Adaptive modules only | Built incrementally in this milestone |

No frozen Catalog v2 / master-dataset identity changes.

---

## 5. Technical Implementation

### 5.1 Architecture principle

Each adaptive concern is an independent module. `AdaptiveLearningPipeline` (alias `AdaptivePipeline`) only sequences calls. This preserves research clarity and FastAPI reuse later.

### 5.2 Configuration (research protocol defaults)

| Constant | Value | Role |
|----------|------:|------|
| `WINDOW_SIZE` | 500 | Recent verified samples retained |
| `MIN_VERIFIED_SAMPLES` | 200 | Reserved gate (configured; wiring deferred to NB09) |
| `CONFIDENCE_THRESHOLD` | 0.90 | Reserved gate (configured; wiring deferred to NB09) |
| `PSI_MODERATE_THRESHOLD` | 0.10 | Qualitative PSI band |
| `PSI_THRESHOLD` | 0.25 | Significant PSI / drifted feature cut-off |
| `KS_ALPHA` | 0.05 | KS significance level |
| `PERFORMANCE_DROP_THRESHOLD` | 0.05 | Minimum F1 drop for degradation |
| `INITIAL_MODEL_VERSION` | v1.0 | First promoted adaptive version |

### 5.3 Ingestion and memory

1. `PredictionLogger.create_prediction_record` assigns UUID, UTC timestamp, confidence = max(p, 1−p), status `PENDING`.
2. `VerificationService.verify` sets status `VERIFIED` and stores `verified_label`.
3. `AdaptiveDatasetManager` appends verified samples; duplicates blocked by `prediction_id`.
4. `SlidingWindowManager` mirrors newly appended samples into a `deque(maxlen=WINDOW_SIZE)`.

### 5.4 Drift signals

- **PSI:** equal-width bins from reference; shared edges; ε smoothing; out-of-range clipping.
- **KS:** `scipy.stats.ks_2samp`; significant when `p < KS_ALPHA`.
- **Performance:** sklearn metrics with `zero_division=0`; degradation when baseline F1 − current F1 ≥ threshold.

### 5.5 Drift decision rule

Adaptive retraining is recommended only when **all** are true:

`psi_trigger AND ks_trigger AND performance_trigger`

Reasons returned include: `No drift`, `Distribution shifted`, `Performance degraded`, `Adaptive retraining recommended`.

### 5.6 Retraining and comparison

- Combined training = original training DF + adaptive verified DF.
- Train **from scratch** (default champion LightGBM hyperparameters via `create_lightgbm` / `train_model`).
- Evaluate candidate on validation only.
- Promote only if candidate F1 **strictly greater** than current F1.

### 5.7 Versioning

Atomic promotion:

1. Stage model  
2. Stage metadata  
3. Stage baseline (+ versioned baseline file)  
4. Archive previous deployment  
5. Replace current (metadata last as commit)

Metadata now stores thresholds, sample counts, `previous_version`, and optional `promotion_reason`.

### 5.8 Orchestration API

- `process_prediction(...)`
- `verify_prediction(...)`
- `evaluate_adaptive_cycle(...)`
- `get_status()`

On cycle exceptions, the pipeline returns a structured status with `error` and preserves the currently deployed model.

### 5.9 Verification evidence

Automated adaptive suite: **105 tests OK**.

---

## 6. Research Decisions

1. Keep adaptive logic notebook-independent for FastAPI reuse.
2. Prefer conjunctive drift triggering to avoid unnecessary retrain under ceiling/coupling conditions.
3. Retrain from scratch (not incremental boosting) for reproducibility and clear provenance.
4. Use F1 as the sole promotion metric; secondary metrics are report-only.
5. Persist PSI baselines with each deployment for auditable distribution comparison.
6. Do **not** claim adaptive research completion until Notebook 09 runs on real splits.
7. Continue disclosing source–label coupling from v09 in all adaptive claims.

---

## 7. Challenges Encountered

1. Nested adaptive sample `features` vs flat ML DataFrames required careful bridging in retraining/pipeline helpers.
2. PSI empty-bin / out-of-range current distributions needed clipping + ε to remain finite.
3. Float boundary cases for exact F1-drop thresholds needed robust comparison.
4. Version promotion race/partial-write risk required staging + atomic replace.
5. Constructor wiring initially created separate `PerformanceMonitor` instances for pipeline vs drift detector.
6. Perfect static metrics (v09) make adaptive gains hard to demonstrate without a controlled drift protocol.
7. `ModelBundle` (static) vs raw estimator + metadata (adaptive deploy) creates an artefact dualism for later serving.
8. Config gates `MIN_VERIFIED_SAMPLES` / `CONFIDENCE_THRESHOLD` are defined but not yet enforced in the cycle.

---

## 8. Solutions Implemented

1. RetrainingEngine flattens nested features / maps `verified_label` → target when needed.
2. PSICalculator clips values onto reference edges and adds ε to percentages.
3. PerformanceMonitor uses `math.isclose` for exact threshold equality.
4. VersionManager writes to `.staging`, archives previous, then replaces current.
5. `create_default()` shares one `PerformanceMonitor` (and PSI/KS) with `DriftDetector`.
6. Explicit milestone boundary: software foundation now; NB09 experiment next.
7. Comparator accepts `f1_score` and `f1` aliases for interoperability.
8. Thresholds centralised in `config.py` for reproducible protocol changes.

---

## 9. Screenshots / Diagrams

See `docs/report-figures/v10/`:

- `v10_progress_timeline.png`
- `v10_adaptive_architecture.png`
- `v10_adaptive_cycle_flow.png`
- `v10_drift_decision_rule.png`
- `v10_version_storage.png`
- `v10_test_coverage.png`
- `v10_complete_vs_remaining.png`

---

## 10. Next Development Tasks

1. **Notebook 09:** bootstrap deployed `v1.0` from champion LightGBM `ModelBundle`.
2. Stream `datasets/ml/demo_stream.csv` (and/or controlled drift subset) through the pipeline.
3. Decide and document enforcement of `MIN_VERIFIED_SAMPLES` / `CONFIDENCE_THRESHOLD`.
4. Define retrain scale protocol (full train vs reproducible subsample).
5. Persist adaptive evaluation artefacts under `reports/adaptive/`.
6. Align adaptive deployment artefacts with `ModelBundle` for FastAPI.
7. Only then implement FastAPI + React demo.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP; static pipeline closed |
| **v10** | **Adaptive backend foundation (modules, drift rule, orchestration, 105 tests)** |

---

## 12. Image Assets

All figures are stored as PNG files under `docs/report-figures/v10/` for dissertation inclusion.
"""


def build_pdf() -> None:
    sty = styles()
    story = []
    story.append(Paragraph(TITLE, sty["CoverTitle"]))
    story.append(Paragraph(f"Project Report {VERSION}", sty["CoverSub"]))
    story.append(Paragraph(MILESTONE, sty["CoverSub"]))
    story.append(Paragraph(f"Date: {REPORT_DATE} (UTC)", sty["CoverSub"]))
    story.append(Paragraph("Author: Banujan Ravishankar", sty["CoverSub"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(
        Paragraph(
            "This report documents the adaptive learning backend foundation built after "
            "static pipeline closure (v09). It covers architecture, algorithms, decisions, "
            "challenges, solutions, verification evidence, and remaining research work.",
            sty["BodyJust"],
        )
    )
    story.extend(maybe_image(FIG / "v10_progress_timeline.png", "Figure 1. Research progress at milestone v10.", sty, aspect=0.42))

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Since Project Report v09, the project implemented a complete adaptive software "
            "stack under <font face='Courier'>src/ml/adaptive/</font>: prediction logging, "
            "verification, adaptive dataset and sliding window, PSI/KS/performance signals, "
            "conjunctive drift detection, candidate retraining, F1-based comparison, atomic "
            "version promotion, and pipeline orchestration. <b>105</b> adaptive tests pass. "
            "Notebook 09 (research experiment) and FastAPI/React remain future work. "
            f"Master dataset SHA-256 remains <font face='Courier'>{MASTER_SHA}</font>.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Independent adaptive modules with Google-style APIs and type hints.",
                "Conjunctive drift gate (PSI ∧ KS ∧ performance).",
                "From-scratch candidate retraining using existing LightGBM utilities.",
                "Atomic VersionManager with versioned baselines and rich metadata.",
                "Orchestration API without duplicating ML logic.",
                "Automated test suite proving module and pipeline behaviour.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["src/ml/adaptive/*", "Adaptive package (11 modules + orchestrator)"],
                ["tests/ml/adaptive/*", "105 adaptive unit/integration tests"],
                ["docs/report-figures/v10/*", "Milestone diagrams"],
                ["docs/Project_Report_v10.*", "This milestone report"],
                ["scripts/generate_project_report_v10*.py", "Report/figure generators"],
            ],
            [2.6 * inch, 4.0 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Frozen Notebooks 01–08 and the static evaluation/explainability packages were "
            "not redesigned. Adaptive work was added as a new subpackage to preserve the "
            "closed static pipeline identity from v09.",
            sty["BodyJust"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.extend(maybe_image(FIG / "v10_adaptive_architecture.png", "Figure 2. Adaptive package architecture.", sty, aspect=0.62))
    story.extend(maybe_image(FIG / "v10_adaptive_cycle_flow.png", "Figure 3. Adaptive cycle orchestration flow.", sty, width=5.4 * inch, aspect=1.05))

    story.append(Paragraph("5.1 Configuration defaults", sty["H2Custom"]))
    story.append(
        styled_table(
            [
                ["Constant", "Value", "Role"],
                ["WINDOW_SIZE", "500", "Sliding window capacity"],
                ["PSI_THRESHOLD", "0.25", "Significant PSI / drifted feature"],
                ["KS_ALPHA", "0.05", "KS significance level"],
                ["PERFORMANCE_DROP_THRESHOLD", "0.05", "F1 degradation trigger"],
                ["INITIAL_MODEL_VERSION", "v1.0", "First adaptive version"],
            ],
            [2.4 * inch, 1.2 * inch, 3.0 * inch],
        )
    )

    story.append(Paragraph("5.2 Drift decision", sty["H2Custom"]))
    story.extend(maybe_image(FIG / "v10_drift_decision_rule.png", "Figure 4. Conjunctive drift decision rule.", sty, aspect=0.52))
    story.append(
        Paragraph(
            "PSI uses equal-width reference bins, shared edges, ε smoothing, and out-of-range "
            "clipping. KS uses <font face='Courier'>scipy.stats.ks_2samp</font>. Performance "
            "uses sklearn metrics with <font face='Courier'>zero_division=0</font>.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5.3 Retrain, compare, promote", sty["H2Custom"]))
    story.append(
        bullets(
            [
                "Combined training = original + adaptive verified samples.",
                "Train from scratch with champion LightGBM hyperparameters by default.",
                "Validate candidate on validation split only.",
                "Promote only if candidate F1 &gt; current F1.",
                "VersionManager stages artefacts, archives previous, then replaces current.",
            ],
            sty["BulletText"],
        )
    )
    story.extend(maybe_image(FIG / "v10_version_storage.png", "Figure 5. Version storage and atomic promotion.", sty, aspect=0.53))

    story.append(PageBreak())
    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Business logic lives in modules; notebooks/API only orchestrate.",
                "Conjunctive drift gating reduces false adaptive updates under ceiling metrics.",
                "From-scratch retrain preferred over incremental updates for provenance.",
                "F1 is the sole promotion criterion.",
                "Persist versioned baselines for auditable PSI comparisons.",
                "Do not claim adaptive research completion before Notebook 09.",
                "Retain source–label coupling disclosure from v09 in adaptive interpretation.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Nested feature dicts vs flat training frames.",
                "PSI empty / out-of-range bins and division-by-zero risk.",
                "Exact F1-drop float boundary behaviour.",
                "Partial deployment writes during promotion.",
                "Duplicate PerformanceMonitor instances in early pipeline wiring.",
                "Near-perfect static metrics make adaptive gains hard without designed drift.",
                "ModelBundle vs raw adaptive estimator artefact dualism.",
                "Configured confidence / min-verified gates not yet enforced in cycle.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Flattening / label mapping helpers in RetrainingEngine and pipeline.",
                "PSI clipping + ε smoothing.",
                "isclose-aware performance degradation comparison.",
                "Staging directory + atomic replace in VersionManager.",
                "Shared monitor/calculators in create_default().",
                "Clear milestone boundary: foundation now, NB09 experiment next.",
                "Metric key aliases (f1 / f1_score) in ModelComparator.",
                "Central config constants for reproducible protocol changes.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.extend(maybe_image(FIG / "v10_test_coverage.png", "Figure 6. Adaptive test coverage by component (total 105).", sty, aspect=0.56))
    story.extend(maybe_image(FIG / "v10_complete_vs_remaining.png", "Figure 7. Complete foundation vs remaining final-goal work.", sty, aspect=0.52))

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Notebook 09: bootstrap deployed v1.0 from champion ModelBundle.",
                "Run demo_stream / controlled-drift adaptive experiment.",
                "Decide enforcement of MIN_VERIFIED_SAMPLES and CONFIDENCE_THRESHOLD.",
                "Define retrain scale protocol (full vs subsample).",
                "Write reports/adaptive artefacts and then FastAPI/React.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Milestone"],
                ["v02–v08", "Dataset → FE → baselines → tuning"],
                ["v09", "NB08 test + SHAP; static pipeline closed"],
                ["v10", "Adaptive backend foundation + orchestration + 105 tests"],
            ],
            [1.3 * inch, 5.3 * inch],
        )
    )

    story.append(Paragraph("12. Image Assets", sty["H1Custom"]))
    story.append(
        Paragraph(
            "All diagrams are stored as separate PNG files under "
            "<font face='Courier'>docs/report-figures/v10/</font> for dissertation use. "
            "Previous reports (v02–v09) are preserved unchanged.",
            sty["BodyJust"],
        )
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"{TITLE} — Report {VERSION}",
        author="Banujan Ravishankar",
    )
    doc.build(story)


def main() -> None:
    OUT_MD.write_text(build_markdown(), encoding="utf-8")
    build_pdf()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
