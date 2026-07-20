"""Generate docs/Project_Report_v05.md and .pdf — Feature Engineering package."""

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
FIG_V05 = DOCS / "report-figures" / "v05"
OUT_PDF = DOCS / "Project_Report_v05.pdf"
OUT_MD = DOCS / "Project_Report_v05.md"

DOCS.mkdir(parents=True, exist_ok=True)

REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v05"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "Feature Engineering Package Implementation: "
    "18 Approved Features + Validator + Pipeline + V&V Freeze"
)

MASTER_ROWS = "1,064,586"
PHISH_ROWS = "65,210"
TRANCO_ROWS = "999,376"
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"
RATIO = "15.326 : 1"
MASTER_VERSION = "url_master_v1.0.0"
CATALOG_VERSION = "2.0.0"
APPROVED = "18"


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

This milestone implements and freezes the URL Feature Engineering software package that materialises Feature Catalog v2 Approved features in reusable Python modules.

Work completed since Project Report v04 (EDA + Catalog v2 + FE Design freeze):

1. **Package scaffold** under `src/feature_engineering/` with constants, utils, extractors, validator, and pipeline.
2. **Production extractors** for all **{APPROVED} Approved** features: Lexical (7), Domain (1), Keyword (8), Statistical (2).
3. **Quality gate** (`validator.py`) for schema lock, dtypes, ranges, and cross-feature consistency — without computing or repairing features.
4. **Orchestration pipeline** with fail-fast policy: Lexical → Domain → Keyword → Statistical (lexical reuse), ordered to `APPROVED_MODEL_FEATURES`.
5. **Shared helpers refactor** into `utils.py` (scheme injection, hostname extraction, IP checks, safe division, URL validation).
6. **Catalog alignment fixes:** statistical features restored to `digit_ratio` / `alpha_ratio`; `has_ip_address` extended to IPv4 **and** IPv6 via `ipaddress.ip_address()`.
7. **Full V&V audit** of the package against Catalog v2, FE Design, Master Dataset Spec, and `constants.py` (overall compliance **8.7 / 10**; **0 critical defects**).

**Master identity unchanged:** `{MASTER_VERSION}`; rows={MASTER_ROWS}; phishing={PHISH_ROWS}; benign={TRANCO_ROWS}; ratio ≈ {RATIO}; SHA-256 `{MASTER_SHA}`.

**Phase status:** Feature Engineering **package** is frozen and ready for Notebook 04. Notebook 04 I/O (load master → matrix → `url_features_v1.csv`) remains pending.

---

## 2. Objectives Completed

1. Create a research-grade Feature Engineering package aligned to Catalog v2 / FE Design.
2. Implement exactly the 18 Approved engineered features (no Evaluate Later / Rejected items).
3. Support single-URL and batch extraction for notebooks, future REST inference, and adaptive learning reuse.
4. Enforce schema and value quality gates without mutating features.
5. Document fail-fast orchestration (no partial vectors, sentinels, or skipped rows).
6. Complete an internal V&V audit before freezing the package for Notebook 04.

---

## 3. Files Added

| Path | Purpose |
|------|---------|
| `src/feature_engineering/__init__.py` | Public package API |
| `src/feature_engineering/constants.py` | Catalog v2 schema lock (18 features + identity) |
| `src/feature_engineering/utils.py` | Shared helpers |
| `src/feature_engineering/lexical.py` | Priority-1 lexical extractor |
| `src/feature_engineering/domain.py` | Priority-2 domain extractor |
| `src/feature_engineering/keyword.py` | Priority-3 keyword extractor |
| `src/feature_engineering/statistical.py` | Priority-4 statistical extractor |
| `src/feature_engineering/validator.py` | Quality gate |
| `src/feature_engineering/pipeline.py` | Orchestration (fail-fast) |
| `src/__init__.py` | Namespace package root |
| `docs/report-figures/v05/*.png` | Milestone diagrams |
| `docs/Project_Report_v05.md` / `.pdf` | This report |
| `scripts/generate_project_report_v05*.py` | Figure + PDF generators |

---

## 4. Files Modified

| Path | Change |
|------|--------|
| `lexical.py` | Implemented 7 features; refined validation/logging; IPv4+IPv6 IP detection; utils imports |
| `domain.py` | Implemented `domain_length`; re-exports `ensure_scheme_for_parsing` |
| `keyword.py` | Implemented 7 flags + `keyword_hit_count` from `CORE_KEYWORDS` |
| `statistical.py` | Implemented `digit_ratio` / `alpha_ratio` with optional lexical reuse |
| `validator.py` | Full schema/value/cross-check quality gate |
| `pipeline.py` | Orchestration + fail-fast documentation |
| `utils.py` | Shared helpers extracted from duplicated private functions |
| Research docs (v04 era) | Catalog v2 / FE Design already frozen; not redefined in this milestone |

Prior reports (`Project_Report_v02`–`v04`) are retained and not overwritten.

---

## 5. Technical Implementation

### 5.1 Package architecture

```text
constants.py / utils.py
        ↓
lexical → domain → keyword → statistical
        ↓
pipeline.py (orchestrate, order, optional validate)
        ↓
validator.py (quality gate only)
```

Path extraction remains omitted (zero Approved path features).

### 5.2 Approved feature inventory (implemented)

**Lexical (7):** `url_length`, `num_dots`, `num_digits`, `num_hyphens`, `num_underscores`, `has_at_symbol`, `has_ip_address`  
**Domain (1):** `domain_length`  
**Keyword (8):** `kw_login`, `kw_verify`, `kw_secure`, `kw_account`, `kw_update`, `kw_bank`, `kw_password`, `keyword_hit_count`  
**Statistical (2):** `digit_ratio`, `alpha_ratio`

Identity columns retained for audit/joins only: `url`, `label`, `source`.

### 5.3 Algorithms and helpers

| Concern | Approach |
|---------|----------|
| Temporary scheme | `ensure_scheme_for_parsing` injects `http://` only when scheme missing (never a protocol feature) |
| Hostname | `urllib.parse.urlparse(...).hostname` (excludes userinfo/port) |
| IP literals | `ipaddress.ip_address` for IPv4 and IPv6 |
| Keywords | Case-insensitive substring match; hit count = distinct matches |
| Ratios | `safe_divide` with `0.0` sentinel + warning on zero length |
| Validation | Exact schema; int/bool/float contracts; ranges; keyword sum; ratio sum ≤ 1 |

### 5.4 Public orchestration APIs

- `extract_features_single(url, *, validate=False)`
- `extract_features_batch(urls, *, validate=False)` → DataFrame
- `build_feature_matrix(master_frame, *, validate=False)` → identity + 18 features
- `run_feature_engineering_pipeline(...)` intentionally raises `NotImplementedError` (CSV I/O deferred to Notebook 04)

### 5.5 V&V audit outcome

| Dimension | Score |
|-----------|------:|
| Architecture | 9.0 |
| Feature definitions | 9.5 |
| Integration | 8.5 |
| Code quality | 8.5 |
| Research alignment | 9.0 |
| Overall compliance | 8.7 |

Critical defects: **0**. Package judged ready to freeze for Notebook 04.

---

## 6. Research Decisions

1. Implement **only** Catalog v2 Approved features; never invent Evaluate Later items in code.
2. Statistical freeze remains `digit_ratio` + `alpha_ratio` (temporary prompt drift to other ratios was reverted).
3. `has_ip_address` must match Catalog: IPv4 **and** IPv6 host literals.
4. Pipeline is fail-fast: preprocessing-valid URLs expected; extractor exceptions propagate.
5. Validator never repairs features; Notebook 04 owns load/export and dtype restoration after CSV.
6. Identity columns are never predictive inputs.
7. Shared helpers consolidated in `utils.py` without behaviour change.
8. End-to-end CSV export remains outside the orchestration module by design.

---

## 7. Challenges Encountered

1. Prompt/catalog mismatch on statistical features (`special_char_ratio` / `average_token_length` vs frozen `alpha_ratio`).
2. Initial `has_ip_address` implemented as IPv4-only while Catalog required IPv4/IPv6.
3. Duplicated private helpers across extractors before `utils.py` refactor.
4. Cross-extractor failure modes (lexical can succeed where domain cannot parse a host) requiring an explicit fail-fast policy.
5. Empty `04_feature_engineering.ipynb` placeholder vs implemented package (notebook still pending).
6. Strict bool validation vs potential CSV round-trip coercion (operational risk for Notebook 04).

---

## 8. Solutions Implemented

1. Restored statistical extractor to Catalog v2 Approved pair; documented authority order.
2. Upgraded IP detection to `ipaddress.ip_address()`.
3. Refactored shared helpers into `utils.py`; kept `ensure_scheme_for_parsing` re-export for public API stability.
4. Documented fail-fast contract in pipeline module and function docstrings.
5. Built validator schema/value/cross-check gate with machine-readable reports.
6. Completed package V&V audit with scored dimensions and freeze recommendation.

---

## 9. Screenshots / Diagrams

Milestone diagrams (`docs/report-figures/v05/`):

- `v05_progress_timeline.png`
- `v05_package_architecture.png`
- `v05_approved_feature_set.png`
- `v05_pipeline_failfast_flow.png`
- `v05_vv_audit_scores.png`

Selected figures are embedded in the PDF edition of this report.

---

## 10. Next Development Tasks

1. Implement `notebooks/urls/04_feature_engineering.ipynb` (replace empty placeholder).
2. Load `{MASTER_VERSION}` master CSV; verify SHA-256 `{MASTER_SHA}`.
3. Call `build_feature_matrix` / batch extraction at full scale (~{MASTER_ROWS} rows).
4. Run `validate_feature_schema` + `validate_feature_values` **in-memory before export**.
5. Export `datasets/processed/urls/url_features_v1.csv` plus validation/statistics reports under `reports/feature-engineering/`.
6. Proceed to Feature Analysis & Selection (Notebook 05 preparation pipeline).
7. Optionally tidy package exports / remove unused `utils` placeholders in a maintenance pass.
8. Issue Project Report v06 after Notebook 04 feature-matrix export completes.

---

## 11. Version History

| Version | Location | Milestone |
|---------|----------|-----------|
| v01 | `progress-report/…v1.pdf` | Initial progress snapshot |
| v02 | `docs/Project_Report_v02.pdf` | Dataset Study + scaffolding |
| v03 | `docs/Project_Report_v03.pdf` | Preprocessing + Catalog v1 + master |
| v04 | `docs/Project_Report_v04.pdf` | EDA + Catalog v2 + FE Design freeze |
| **v05** | `docs/Project_Report_v05.pdf` (this document) | FE package implementation + V&V freeze |

---

## 12. Images (separate PNG assets)

All newly generated milestone diagrams for this report are stored under:

`docs/report-figures/v05/`

Prior report figures under `docs/report-figures/v04/` and `reports/eda/` are retained.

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
            f"Date: {REPORT_DATE} (UTC) &nbsp;|&nbsp; Branch: feature/url-pipeline",
            sty["CoverSub"],
        )
    )
    story.append(Spacer(1, 0.15 * inch))
    story.append(
        Paragraph(
            f"Catalog v2: {APPROVED} Approved features implemented &nbsp;|&nbsp; "
            f"Master: {MASTER_VERSION} ({MASTER_ROWS} rows)",
            sty["CoverSub"],
        )
    )
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("1. Executive Summary", sty["H1Custom"]))
    story.append(
        Paragraph(
            "This milestone implements and freezes the URL Feature Engineering package that "
            f"materialises all {APPROVED} Catalog v2 Approved features in reusable modules "
            "(lexical, domain, keyword, statistical), plus validator and fail-fast pipeline "
            "orchestration. A full V&V audit scored overall compliance 8.7/10 with zero "
            "critical defects. Notebook 04 I/O export of url_features_v1.csv remains pending.",
            sty["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            f"Master SHA-256 <font face='Courier' size='8'>{MASTER_SHA}</font>.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("2. Objectives Completed", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Scaffold and implement src/feature_engineering package.",
                f"Extract exactly {APPROVED} Approved features (no Evaluate Later / Rejected).",
                "Add validator quality gate and fail-fast pipeline orchestration.",
                "Align IP detection to IPv4/IPv6; restore statistical Catalog pair.",
                "Complete V&V audit and freeze package for Notebook 04.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("3. Files Added", sty["H1Custom"]))
    story.append(
        styled_table(
            [
                ["Path", "Purpose"],
                ["src/feature_engineering/*.py", "Full FE package (9 modules)"],
                ["docs/report-figures/v05/*.png", "Milestone diagrams"],
                ["docs/Project_Report_v05.md|.pdf", "This report"],
                ["scripts/generate_project_report_v05*.py", "Generators"],
            ],
            [3.2 * inch, 3.4 * inch],
        )
    )

    story.append(Paragraph("4. Files Modified", sty["H1Custom"]))
    story.append(
        Paragraph(
            "All extractor/validator/pipeline/utils modules evolved from placeholders to "
            "production implementations under Catalog v2 authority. Prior milestone reports "
            "v02–v04 are preserved unchanged.",
            sty["BodyJust"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5. Technical Implementation", sty["H1Custom"]))
    story.append(Paragraph("5.1 Progress since v04", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V05 / "v05_progress_timeline.png",
            "Figure 1. Progress timeline from Report v04 freeze to v05 package freeze.",
            sty,
            width=6.2 * inch,
            aspect=0.46,
        )
    )

    story.append(Paragraph("5.2 Package architecture", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V05 / "v05_package_architecture.png",
            "Figure 2. Feature Engineering package architecture.",
            sty,
            width=6.2 * inch,
            aspect=0.64,
        )
    )

    story.append(Paragraph("5.3 Approved feature set", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V05 / "v05_approved_feature_set.png",
            "Figure 3. Eighteen Approved engineered features implemented in code.",
            sty,
            width=6.2 * inch,
            aspect=0.56,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("5.4 Fail-fast orchestration", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V05 / "v05_pipeline_failfast_flow.png",
            "Figure 4. Pipeline extraction order and fail-fast contract.",
            sty,
            width=6.0 * inch,
            aspect=0.65,
        )
    )

    story.append(Paragraph("5.5 V&V audit scores", sty["H2Custom"]))
    story.extend(
        maybe_image(
            FIG_V05 / "v05_vv_audit_scores.png",
            "Figure 5. Verification & Validation audit scores (critical defects: 0).",
            sty,
            width=6.2 * inch,
            aspect=0.54,
        )
    )

    story.append(
        styled_table(
            [
                ["API", "Role"],
                ["extract_features_single", "One ordered 18-feature vector"],
                ["extract_features_batch", "Batch DataFrame (order preserved)"],
                ["build_feature_matrix", "Identity + model features (in-memory)"],
                ["validate_feature_schema/values", "Quality gates (no repair)"],
            ],
            [2.4 * inch, 4.2 * inch],
        )
    )

    story.append(Paragraph("6. Research Decisions", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Catalog v2 remains binding; code implements Approved features only.",
                "Statistical features: digit_ratio + alpha_ratio only.",
                "has_ip_address detects IPv4 and IPv6 host literals.",
                "Pipeline fail-fast; invalid rows handled outside orchestration.",
                "CSV I/O deferred to Notebook 04 by design.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("7. Challenges Encountered", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Statistical prompt drift vs frozen Catalog — restored Catalog pair.",
                "IPv4-only IP feature vs Catalog IPv4/IPv6 — upgraded.",
                "Helper duplication — refactored into utils.py.",
                "Cross-extractor parse failures — documented fail-fast policy.",
            ],
            sty["BulletText"],
        )
    )

    story.append(Paragraph("8. Solutions Implemented", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Authority-ordered implementation (Catalog → Design → constants).",
                "Shared utils + public API-stable scheme helper re-export.",
                "Validator schema/value/cross-feature reports.",
                "V&V audit with freeze recommendation for Notebook 04.",
            ],
            sty["BulletText"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("9. Screenshots / Diagrams", sty["H1Custom"]))
    story.append(
        Paragraph(
            "All milestone diagrams are stored under "
            "<font face='Courier' size='8'>docs/report-figures/v05/</font> "
            "and embedded above.",
            sty["BodyJust"],
        )
    )

    story.append(Paragraph("10. Next Development Tasks", sty["H1Custom"]))
    story.append(
        bullets(
            [
                "Implement notebooks/urls/04_feature_engineering.ipynb.",
                f"Verify master SHA-256 {MASTER_SHA[:16]}… and extract full matrix.",
                "Validate in-memory, then export url_features_v1.csv + reports.",
                "Begin Feature Analysis & Selection (Notebook 05 preparation).",
                "Issue Project Report v06 after feature-matrix export.",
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
                ["v05", "docs/Project_Report_v05.pdf", "FE package + V&V freeze"],
            ],
            [0.8 * inch, 2.4 * inch, 3.4 * inch],
        )
    )

    story.append(Paragraph("12. Image Asset Locations", sty["H1Custom"]))
    story.append(
        Paragraph(
            "New diagrams: <font face='Courier' size='8'>docs/report-figures/v05/</font>. "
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
    from generate_project_report_v05_figures import main as make_figs

    make_figs()
    OUT_MD.write_text(build_markdown(), encoding="utf-8")
    build_pdf()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
