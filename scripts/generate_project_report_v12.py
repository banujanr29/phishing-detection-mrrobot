"""Generate docs/Project_Report_v12.md and .pdf — FE v2 → adaptive bootstrap & audit."""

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
FIG = DOCS / "report-figures" / "v12"
OUT_PDF = DOCS / "Project_Report_v12.pdf"
OUT_MD = DOCS / "Project_Report_v12.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v12"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "FE v2 Canonicalization Implementation, Supervised Retrain (NB04–NB08), "
    "Adaptive Deployment Bootstrap v1.0, and Pre–Notebook 09 Audit"
)
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"


def styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=base["Title"],
            fontSize=15,
            leading=19,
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
        ParagraphStyle(name="BulletText", parent=base["Normal"], fontSize=9.5, leading=12)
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
        ParagraphStyle(name="SmallCell", parent=base["Normal"], fontSize=7.5, leading=9.5)
    )
    return base


def bullets(items, style):
    return ListFlowable(
        [
            ListItem(Paragraph(i, style), leftIndent=12, bulletColor=colors.HexColor("#2F4F4F"))
            for i in items
        ],
        bulletType="bullet",
        start="•",
    )


def styled_table(rows, col_widths):
    sty = styles()
    wrapped = []
    for r_i, row in enumerate(rows):
        wrapped.append(
            [
                Paragraph(f"<b>{c}</b>" if r_i == 0 else str(c), sty["SmallCell"])
                for c in row
            ]
        )
    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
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

This milestone implements the **Feature Engineering v2** decision frozen in Project Report v11, regenerates the full supervised URL pipeline (Notebooks 04–08), re-scores **PhiUSIIL** under the new contract, **bootstraps adaptive deployment v1.0**, and completes a **read-only architectural audit** of `src/ml/adaptive/` before Notebook 09.

Work completed since Project Report v11:

1. Implemented official URL canonicalization in the shared FE layer (`normalize_url`, default `canonicalize=True`).
2. Versioned the feature matrix as `url_features_v2.csv` with contract `fe_v2_canonical`; preserved FE v1 artefacts as ablation.
3. Regenerated NB04→NB08; new production champion is **XGBoost** (validation F1 0.9171 vs LightGBM 0.9168).
4. Honest test F1 ≈ **0.924** (vs FE v1 near-perfect ceiling ≈ 1.0).
5. Re-evaluated PhiUSIIL with FE v2 + XGBoost + polarity remap: Acc **0.811**, F1 **0.719**, ROC-AUC **0.820**.
6. Bootstrapped `models/deployed/` v1.0 from the XGBoost champion (no retrain; VersionManager-compatible).
7. Audited the adaptive framework end-to-end (cycle, conjunctive drift, window, PSI/KS, retrain, promote, gaps).

**Master identity unchanged** (SHA-256 `{MASTER_SHA}`).  
**Catalog v2 (18 Approved features) unchanged.**  
**Adaptive business logic not modified** during bootstrap/audit.

**Phase status:** Official FE v2 supervised pipeline closed; adaptive deployment bootstrapped; Notebook 09 ready pending gap decisions.

---

## 2. Objectives Completed

1. Implement FE-layer URL canonicalization without rewriting the master dataset or EDA notebooks.
2. Preserve FE v1 matrices, ML splits, and champion as reproducible ablation baselines.
3. Regenerate feature matrix, ML splits, baselines, tuning, evaluation, and explainability under FE v2.
4. Select and freeze a new production champion under the Notebook 07 validation protocol.
5. Re-score PhiUSIIL under FE v2 with correct project polarity.
6. Bootstrap adaptive deployment artefacts from the FE v2 champion without retraining.
7. Document exact adaptive runtime behaviour and pre–NB09 gaps (audit only).

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `datasets/processed/urls/url_features_v2.csv` | Official FE v2 feature matrix |
| `datasets/ml/*` (regenerated) | FE v2 train/val/test ML splits |
| `datasets/ml_fe_v1/` | Archived FE v1 ML splits |
| `models/archive/fe_v1/tuned/LightGBM/` | Archived FE v1 champion |
| `models/tuned/XGBoost/model_bundle.joblib` | Official FE v2 champion bundle |
| `models/deployed/champion.joblib` | Serving ModelBundle copy |
| `models/deployed/current_model.joblib` | VersionManager estimator |
| `models/deployed/metadata.json` | Deployment metadata v1.0 |
| `models/deployed/baseline_distribution.csv` | PSI baseline (train features) |
| `models/deployed/baseline_v1.0.csv` | Versioned PSI baseline |
| `scripts/migrate_fe_v2_canonical.py` | FE v2 migration helper |
| `scripts/run_url_notebooks_inplace.py` | Reproducible NB04–08 runner |
| `scripts/bootstrap_adaptive_v1.py` | Adaptive deployment bootstrap |
| `reports/evaluation/*`, `reports/tuning/*`, `reports/phiusiil_baseline/*` | Regenerated / re-scored artefacts |
| `docs/report-figures/v12/*` | Milestone diagrams |
| `docs/Project_Report_v12.md` / `.pdf` | This report |
| `scripts/generate_project_report_v12*.py` | Report generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `src/feature_engineering/utils.py` | Added `normalize_url`; fixed leading-scheme parse safety |
| `src/feature_engineering/pipeline.py` | Default `canonicalize=True` in extractors |
| `src/feature_engineering/constants.py` | `FEATURE_MATRIX_VERSION=v2`, `FEATURE_ENGINEERING_CONTRACT=fe_v2_canonical` |
| `src/ml/constants.py` | Champion path → XGBoost; FE v2 path exports |
| `src/ml/io.py` / evaluation scripts | FE v2 provenance; champion bundle path |
| `notebooks/urls/04`–`08` | Re-executed on FE v2 (outputs regenerated) |
| `src/ml/adaptive/*` | **Not modified** (bootstrap + audit only) |

---

## 5. Technical Implementation

### 5.1 FE v2 canonicalization

Canonicalization is applied **once** inside `extract_features_single` / `extract_features_batch` when `canonicalize=True` (default):

- lowercase
- strip `http://` / `https://`
- strip leading `www.`
- preserve host, path, query, fragment
- drop explicit ports and userinfo
- IPv6 literals re-wrapped for safe later parsing

`ensure_scheme_for_parsing` was corrected to detect schemes only at the **start** of the string, preventing nested `https://` in query strings from breaking host extraction after scheme strip.

Master CSV and Notebooks 01–03 remain protocol-preserving science; only FE regeneration changes representation for modelling.

### 5.2 Supervised regeneration (NB04–NB08)

| Stage | Result |
|-------|--------|
| NB04 | `url_features_v2.csv` (~1.06M × 21) |
| NB05 | `datasets/ml/` from v2; FE v1 splits archived |
| NB06 | Baselines retrained on FE v2 |
| NB07 | Tuned models; champion **XGBoost** (val F1 **0.9171** > LightGBM **0.9168**) |
| NB08 | Test F1 **0.9239**; SHAP on frozen champion; no retrain in NB08 |

### 5.3 Notebook 08 test metrics (FE v2 XGBoost)

| Metric | Value |
|--------|------:|
| Accuracy | 0.9912 |
| Precision | 0.9771 |
| Recall | 0.8763 |
| F1 | 0.9239 |
| ROC-AUC | 0.9912 |
| PR-AUC | 0.9614 |
| Test n | 106,359 |

Interpretation: FE v2 yields an **honest** in-distribution ceiling (≈0.92 F1) instead of the FE v1 near-perfect artefact that failed externally.

### 5.4 PhiUSIIL re-score (FE v2 + XGBoost + polarity remap)

| Metric | Value |
|--------|------:|
| Accuracy | 0.811 |
| Precision | 0.992 |
| Recall | 0.564 |
| F1 | 0.719 |
| ROC-AUC | 0.820 |
| FP / FN | 479 / 44,047 |
| F1 drop vs NB08 | ≈ 0.205 |

Polarity remap remains mandatory: `y_project = 1 − label_uci`.

### 5.5 Adaptive deployment bootstrap v1.0

Copied / derived from `models/tuned/XGBoost/model_bundle.joblib` without retraining:

- `champion.joblib` — full `ModelBundle`
- `current_model.joblib` — `XGBClassifier` for `VersionManager`
- `metadata.json` — version `v1.0`, contract `fe_v2_canonical`, production status, VersionManager fields
- PSI baselines from `datasets/ml/train.csv` (850,868 × 18)

### 5.6 Adaptive framework audit (behaviour summary)

| Topic | Audited behaviour |
|-------|-------------------|
| Cycle | Caller-driven: `process_prediction` → `verify_prediction` → `evaluate_adaptive_cycle` |
| Retrain gate | Window full (500) **and** PSI ∧ KS ∧ performance |
| PSI trigger | Any feature PSI ≥ 0.25 |
| KS trigger | Any feature p < 0.05 (no p-value combination) |
| Performance | Window F1 drop ≥ 0.05 vs deployed baseline F1 |
| Train data | Original train ∪ **all** adaptive samples (not window-only) |
| Candidate eval | Validation split; promote if candidate F1 > current F1 |
| Promote | Atomic `VersionManager.promote_candidate` (estimator + metadata + baseline CSV) |

---

## 6. Research Decisions

1. Canonicalization lives in the **FE layer**, not the master rewrite (v11 decision executed).
2. FE v1 artefacts retained as **Baseline A** ablation; FE v2 is official.
3. Champion family may change under FE v2 — selected **XGBoost** by validation F1 protocol.
4. Prefer honest in-distribution F1 over artefact ceiling ≈ 1.0.
5. Adaptive bootstrap uses the FE v2 XGBoost champion; **no** adaptive retrain during bootstrap.
6. VersionManager layout is authoritative (`current_model.joblib` + CSV baseline); `champion.joblib` is a serving convenience copy.
7. Audit before NB09 — document gaps rather than silently changing adaptive logic mid-stream.
8. Master SHA remains the scientific identity of the URL corpus.

---

## 7. Challenges Encountered

1. Nested scheme strings after canonicalize broke host parsing until leading-scheme detection was fixed.
2. Jupyter kernel instability on Windows required an in-place notebook runner script.
3. FE v1 LightGBM champion conflicted with FE v2 regeneration — required archive + path updates.
4. Champion flipped from LightGBM → XGBoost; adaptive `RetrainingEngine` still defaults to LightGBM (documented gap).
5. User-facing deploy names (`champion.joblib`) differ from VersionManager (`current_model.joblib`) — both bootstrapped.
6. Config defines `MIN_VERIFIED_SAMPLES` and `CONFIDENCE_THRESHOLD` but the pipeline does not enforce them.
7. PhiUSIIL still shows large false-negative mass (recall 0.564) — adaptive learning remains scientifically justified.
8. Dual artefacts (`champion.joblib` vs promoted estimator) can diverge after future promotions unless NB09 aligns them.

---

## 8. Solutions Implemented

1. Official `normalize_url` + default canonicalize in shared extractors.
2. Versioned FE matrix/contract constants; migration and notebook runner scripts for reproducibility.
3. Archived FE v1 ML data and champion; regenerated NB04–NB08 under FE v2.
4. Selected XGBoost via existing validation-F1 protocol; updated `CHAMPION_BUNDLE_PATH`.
5. Re-scored PhiUSIIL with FE v2 + polarity remap; published metrics under `reports/phiusiil_baseline/`.
6. Bootstrap script writing VersionManager-compatible deploy artefacts + ModelBundle copy.
7. Full adaptive audit documenting conjunctive drift, window semantics, and NB09 gaps (no code change).

---

## 9. Screenshots / Diagrams

See `docs/report-figures/v12/`:

- `v12_progress_timeline.png`
- `v12_fe_v2_architecture.png`
- `v12_regen_pipeline.png`
- `v12_champion_selection.png`
- `v12_test_metrics_fe_v1_vs_v2.png`
- `v12_phiusiil_fe_v2.png`
- `v12_deployment_bootstrap.png`
- `v12_adaptive_cycle_audit.png`
- `v12_nb09_gaps.png`

---

## 10. Next Development Tasks

1. Implement **Notebook 09** adaptive simulation on FE v2 streams.
2. Decide and wire: **XGBoost trainer alignment** for `RetrainingEngine`.
3. Decide whether to enforce `MIN_VERIFIED_SAMPLES` and `CONFIDENCE_THRESHOLD`.
4. Define stream cadence (when `evaluate_adaptive_cycle` is invoked).
5. Clarify train protocol: window-only vs full adaptive history (current = full history).
6. Optionally persist prediction log / adaptive dataset to `datasets/adaptive/`.
7. Keep `champion.joblib` in sync with promotions (or retire dual artefact).
8. Soft / progressive drift modes only if justified by NB09 experiments.
9. FastAPI / React after adaptive simulation evidence is stable.

---

## 11. Version History

| Version | Milestone |
|---------|-----------|
| v02–v08 | Dataset → FE → baselines → tuning |
| v09 | Notebook 08 test evaluation + SHAP; static pipeline closed |
| v10 | Adaptive backend foundation (modules, drift rule, orchestration, 105 tests) |
| v11 | PhiUSIIL external eval, RCA, canonicalization experiment, FE v2 **decision** |
| **v12** | **FE v2 implementation, NB04–NB08 retrain (XGBoost), PhiUSIIL re-score, adaptive deploy v1.0 bootstrap, pre-NB09 audit** |

---

## 12. Image Assets

All milestone figures are stored as PNG files under `docs/report-figures/v12/` for dissertation inclusion. Text and numeric annotations are sized for readability (large labels, spaced layouts, high DPI).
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
    story.append(Paragraph(f"Date: {REPORT_DATE} (UTC)", sty["CoverSub"]))
    story.append(Paragraph("Author: Banujan Ravishankar", sty["CoverSub"]))
    story.append(Spacer(1, 0.2 * inch))
    story.extend(
        maybe_image(
            FIG / "v12_progress_timeline.png",
            "Figure 1. Milestone progress from v11 decision to NB09 readiness.",
            sty,
            aspect=0.42,
        )
    )

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This milestone executes the Feature Engineering v2 decision from Project Report v11: "
            "official URL canonicalization in the shared FE layer, regeneration of Notebooks 04–08, "
            "selection of an XGBoost production champion, PhiUSIIL re-score under FE v2, bootstrap of "
            "adaptive deployment v1.0, and a read-only audit of the adaptive framework before Notebook 09. "
            f"The master URL dataset identity remains SHA-256 <font face='Courier'>{MASTER_SHA}</font>. "
            "Catalog v2 feature definitions and adaptive business logic were not altered during bootstrap/audit.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Implement FE-layer canonicalize without rewriting master/EDA.",
                "Preserve FE v1 artefacts as ablation baselines.",
                "Regenerate NB04–NB08 and freeze an FE v2 champion.",
                "Re-score PhiUSIIL with polarity remap under FE v2.",
                "Bootstrap adaptive deploy v1.0 without retraining.",
                "Audit adaptive behaviour and document NB09 gaps.",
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
                ["url_features_v2.csv / datasets/ml/*", "FE v2 matrix and ML splits"],
                ["datasets/ml_fe_v1/ + archive/fe_v1/", "FE v1 ablation artefacts"],
                ["models/tuned/XGBoost/model_bundle.joblib", "Official FE v2 champion"],
                ["models/deployed/*", "Adaptive deployment v1.0"],
                ["scripts/bootstrap_adaptive_v1.py", "Reproducible deploy bootstrap"],
                ["scripts/migrate_fe_v2_canonical.py", "FE v2 migration helper"],
                ["scripts/run_url_notebooks_inplace.py", "NB04–08 runner"],
                ["docs/report-figures/v12/*", "Milestone figures"],
            ],
            [3.3 * inch, 3.3 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        Paragraph(
            "Primary modifications are in <font face='Courier'>src/feature_engineering/*</font> "
            "(normalize_url, canonicalize default, version constants, scheme-parse fix), "
            "ML constants/champion paths, and regenerated notebook outputs for NB04–NB08. "
            "The adaptive package was <b>not modified</b> during bootstrap or audit.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(Paragraph("5.1 FE v2 architecture", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_fe_v2_architecture.png",
            "Figure 2. Canonicalization in the shared FE layer; master/EDA unchanged.",
            sty,
            aspect=0.55,
        )
    )

    story.append(Paragraph("5.2 Regeneration path", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_regen_pipeline.png",
            "Figure 3. Official NB04→NB08 regeneration under FE v2.",
            sty,
            aspect=0.40,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5.3 Champion selection", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_champion_selection.png",
            "Figure 4. Validation F1 — XGBoost selected as FE v2 champion.",
            sty,
            aspect=0.52,
        )
    )
    story.append(
        styled_table(
            [
                ["Model", "Validation F1", "Best CV F1"],
                ["XGBoost (champion)", "0.9171", "0.9231"],
                ["LightGBM", "0.9168", "0.9232"],
                ["Logistic Regression", "0.8966", "0.9005"],
            ],
            [2.4 * inch, 2.0 * inch, 2.0 * inch],
        )
    )

    story.append(Paragraph("5.4 Test metrics (Notebook 08)", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_test_metrics_fe_v1_vs_v2.png",
            "Figure 5. FE v1 ceiling vs FE v2 honest test metrics.",
            sty,
            aspect=0.50,
        )
    )
    story.append(
        styled_table(
            [
                ["Metric", "FE v2 XGBoost (test)"],
                ["Accuracy", "0.9912"],
                ["Precision", "0.9771"],
                ["Recall", "0.8763"],
                ["F1", "0.9239"],
                ["ROC-AUC", "0.9912"],
                ["PR-AUC", "0.9614"],
            ],
            [3.2 * inch, 3.2 * inch],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5.5 PhiUSIIL external re-score", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_phiusiil_fe_v2.png",
            "Figure 6. PhiUSIIL metrics and confusion under FE v2 + polarity remap.",
            sty,
            aspect=0.42,
        )
    )
    story.append(
        Paragraph(
            "With FE v2 + XGBoost + <font face='Courier'>y = 1 − label_uci</font>, PhiUSIIL reaches "
            "accuracy 0.811, F1 0.719, ROC-AUC 0.820 (FP 479, FN 44,047). External F1 remains below "
            "the in-distribution test F1 (drop ≈ 0.205), motivating adaptive learning after FE alignment.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("5.6 Adaptive deployment bootstrap", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_deployment_bootstrap.png",
            "Figure 7. Deployed artefact layout for adaptive v1.0.",
            sty,
            aspect=0.52,
        )
    )

    story.append(Paragraph("5.7 Adaptive cycle audit", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_adaptive_cycle_audit.png",
            "Figure 8. Audited adaptive cycle and conjunctive drift gate.",
            sty,
            aspect=0.52,
        )
    )
    story.append(
        Paragraph(
            "Retraining requires a full sliding window (500) and the conjunctive rule "
            "<b>PSI ∧ KS ∧ performance</b>. Training uses original train plus all verified adaptive "
            "samples; promotion requires candidate validation F1 strictly greater than current F1.",
            sty["BodyJust"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Canonicalize in FE; keep master/EDA unchanged.",
                "Retain FE v1 as Baseline A; FE v2 is official.",
                "Accept XGBoost as FE v2 champion under validation F1 protocol.",
                "Prefer honest ≈0.92 test F1 over FE v1 ceiling ≈1.0.",
                "Bootstrap adaptive deploy from FE v2 champion without retrain.",
                "Treat VersionManager paths as authoritative for adaptive state.",
                "Audit gaps before changing adaptive logic in Notebook 09.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Nested schemes after canonicalize required leading-scheme parse fix.",
                "Windows Jupyter instability → notebook runner script.",
                "Champion family change (LightGBM → XGBoost) vs adaptive LightGBM default.",
                "Dual deploy artefacts (ModelBundle vs bare estimator).",
                "Unused config gates (min verified / confidence).",
                "Residual PhiUSIIL false-negative mass after FE alignment.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Official normalize_url + FE v2 contract/version constants.",
                "Archive FE v1; regenerate NB04–NB08; freeze XGBoost champion.",
                "PhiUSIIL re-score with polarity remap under FE v2.",
                "bootstrap_adaptive_v1.py for VersionManager-compatible deploy.",
                "Read-only adaptive audit documenting exact triggers and gaps.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.append(
        Paragraph(
            "All figures are stored under <font face='Courier'>docs/report-figures/v12/</font> "
            "with large readable labels suitable for dissertation inclusion.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.extend(
        maybe_image(
            FIG / "v12_nb09_gaps.png",
            "Figure 9. Pre–Notebook 09 gaps from the adaptive audit.",
            sty,
            aspect=0.52,
        )
    )
    story.append(
        bullets(
            [
                "Author Notebook 09 adaptive simulation on FE v2.",
                "Align RetrainingEngine with XGBoost champion recipe.",
                "Decide enforcement of min-verified and confidence gates.",
                "Define evaluate_adaptive_cycle cadence for streams.",
                "Clarify window-only vs full-history training protocol.",
                "Optional persistence for prediction log / adaptive dataset.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("11. Version History", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Version", "Milestone"],
                ["v09", "NB08 evaluation + SHAP; static pipeline closed"],
                ["v10", "Adaptive backend foundation (105 tests)"],
                ["v11", "PhiUSIIL RCA + FE v2 decision (no FE code yet)"],
                ["v12", "FE v2 implement + retrain + deploy bootstrap + audit"],
            ],
            [1.2 * inch, 5.4 * inch],
        )
    )

    story.append(Paragraph("12. Image Assets", sty["H1Custom"]))
    story.append(
        Paragraph(
            "PNG assets in <font face='Courier'>docs/report-figures/v12/</font> are generated at "
            "high DPI with spaced layouts so text and numbers remain clearly readable.",
            sty["BodyJust"],
        )
    )

    doc.build(story)


def main() -> None:
    OUT_MD.write_text(build_markdown(), encoding="utf-8")
    build_pdf()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
