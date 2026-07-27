"""Generate docs/Project_Report_v15.pdf (Markdown authored at docs/Project_Report_v15.md)."""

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
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = DOCS / "report-figures" / "v15"
OUT_PDF = DOCS / "Project_Report_v15.pdf"
OUT_MD = DOCS / "Project_Report_v15.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v15"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "Experiment E Promotion Post-Mortem, DeepURLBench External Dataset Acquisition, "
    "and Experiment F External DDAP Validation"
)
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"


def styles():
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(name="CoverTitle", parent=base["Title"], fontSize=14, leading=18, alignment=TA_CENTER, spaceAfter=10))
    base.add(ParagraphStyle(name="CoverSub", parent=base["Normal"], fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=4))
    base.add(ParagraphStyle(name="H1Custom", parent=base["Heading1"], fontSize=13, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1f3333")))
    base.add(ParagraphStyle(name="H2Custom", parent=base["Heading2"], fontSize=11, spaceBefore=9, spaceAfter=4, textColor=colors.HexColor("#2F4F4F")))
    base.add(ParagraphStyle(name="BodyJust", parent=base["Normal"], fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=6))
    base.add(ParagraphStyle(name="BulletBody", parent=base["Normal"], fontSize=9.5, leading=12.5, leftIndent=8, spaceAfter=2))
    base.add(ParagraphStyle(name="Eq", parent=base["Code"], fontSize=8.5, leading=11, backColor=colors.HexColor("#F5F7F7"), borderPadding=6, spaceBefore=4, spaceAfter=8))
    base.add(ParagraphStyle(name="Caption", parent=base["Normal"], fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#444444"), spaceBefore=2, spaceAfter=10))
    return base


def p(style, text):
    return Paragraph(text.replace("\n", "<br/>"), style)


def bullets(style, items):
    return ListFlowable(
        [ListItem(Paragraph(i, style), leftIndent=12, bulletColor=colors.HexColor("#2F4F4F")) for i in items],
        bulletType="bullet", start="•",
    )


def table(data, col_widths):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F4F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#88A0A0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F8F8")]),
    ]))
    return t


def add_fig(story, name, caption, s, width=6.3 * inch):
    path = FIG / name
    if path.exists():
        story.append(Image(str(path), width=width, height=width * 0.55))
        story.append(p(s["Caption"], caption))


def verify_markdown():
    if not OUT_MD.exists():
        raise FileNotFoundError(f"Expected {OUT_MD}")
    print("Preserved authored markdown:", OUT_MD, f"({OUT_MD.stat().st_size} bytes)")


def build_pdf():
    s = styles()
    story = []

    story.append(Spacer(1, 1.0 * inch))
    story.append(p(s["CoverTitle"], TITLE))
    story.append(p(s["CoverSub"], f"<b>Project Report {VERSION}</b>"))
    story.append(p(s["CoverSub"], MILESTONE))
    story.append(p(s["CoverSub"], f"Date (UTC): {REPORT_DATE}"))
    story.append(p(s["CoverSub"], "Author: Banujan Ravishankar"))
    story.append(p(s["CoverSub"], "Branch: feature/url-adaptive-learning-pipeline-v2"))
    story.append(Spacer(1, 0.25 * inch))
    story.append(p(s["CoverSub"], "Frozen stack: FE v2 · XGBoost · DDAP (Exp F external validation)"))
    story.append(p(s["CoverSub"], f"Master SHA-256: {MASTER_SHA[:24]}…"))
    story.append(PageBreak())

    # 1 Executive Summary
    story.append(p(s["H1Custom"], "1. Executive Summary"))
    story.append(p(s["BodyJust"],
        "This report documents all research completed after Project Report v14. v14 closed with nine "
        "DDAP promotions on PhiUSIIL (Experiment E-dev, v1.0 → v1.9). This milestone delivers: "
        "(1) Experiment E promotion post-mortem, (2) DeepURLBench acquisition and audit, and "
        "(3) Experiment F — external validation of frozen DDAP on DeepURLBench without retuning."))
    story.append(table([
        ["Study", "Promotions", "Primary outcome"],
        ["E post-mortem", "9 (15.8%)", "WEAK POSITIVE; do not run full Exp E"],
        ["DeepURLBench audit", "—", "50,399 rows; 158 norm overlap removed for F"],
        ["Experiment F", "59 (60.8%)", "MODERATE EXTERNAL SUPPORT; 0 leakage"],
    ], [2.0 * inch, 1.3 * inch, 3.2 * inch]))
    add_fig(story, "v15_milestone_timeline.png", "Figure 1. Milestone timeline since Project Report v14.", s)

    # 2 Objectives
    story.append(p(s["H1Custom"], "2. Objectives Completed"))
    story.append(bullets(s["BulletBody"], [
        "Experiment E promotion post-mortem: 17-part analysis, 8 figures, Notebook 11 §13.",
        "DeepURLBench remote acquisition (fsspec + pyarrow); full audit under reports/external_validation/.",
        "Stream freeze: remove 158 normalized internal overlaps; SHA-256 hash persisted.",
        "Experiment F pre-registration before model execution (W, H, δ, v1.0 start).",
        "Seven protocol tests + smoke validation; full run on 50,241 rows (~43 min).",
        "Notebook 12 executed with embedded outputs for viva presentation.",
    ]))

    # 3–4 Files
    story.append(p(s["H1Custom"], "3. Files Added"))
    story.append(table([
        ["Path", "Purpose"],
        ["src/ml/experiment_e_promotion_postmortem.py", "E-dev promotion analysis"],
        ["src/ml/experiment_f*.py", "Freeze, orchestration, analysis, plots"],
        ["scripts/prepare_deepurlbench_external.py", "Remote dataset acquisition"],
        ["scripts/run_experiment_f.py", "Experiment F CLI + smoke"],
        ["tests/ml/test_experiment_f.py", "Protocol tests (7/7 pass)"],
        ["data/external/deepurlbench/*", "Audited + frozen streams"],
        ["reports/experiment_f/**", "Full F artefacts + 11 figures"],
        ["notebooks/12_experiment_f_*.ipynb", "Viva notebook"],
        ["docs/report-figures/v15/**", "Milestone figures"],
    ], [2.7 * inch, 3.7 * inch]))

    story.append(PageBreak())

    # 5 Technical
    story.append(p(s["H1Custom"], "5. Technical Implementation"))

    story.append(p(s["H2Custom"], "5.1 Experiment E promotion post-mortem"))
    story.append(Preformatted(
        "PROMOTE <=> overlap=0 AND F1_recent_c > F1_recent_d\n"
        "              AND F1_hist_c >= F1_hist_d - delta\n"
        "delta = 0.004945 (pre-registered)\n"
        "Paired bootstrap: B=2000, seed=42 on holdout predictions",
        s["Eq"]))
    story.append(p(s["BodyJust"],
        "<b>Results:</b> 9 promotions (1 Medium, 8 Hard); mean promoted ΔRecent F1 = 0.00411; "
        "0/9 bootstrap CIs exclude zero; sequential δ accumulation vs v1.0 = False; "
        "verdict WEAK POSITIVE EVIDENCE; recommendation DO NOT RUN full Experiment E."))
    add_fig(story, "v15_e_postmortem.png", "Figure 2. E-dev promotion magnitude and tier breakdown.", s)

    story.append(p(s["H2Custom"], "5.2 DeepURLBench acquisition and audit"))
    add_fig(story, "v15_deepurlbench_audit.png", "Figure 3. DeepURLBench audit summary.", s)
    story.append(p(s["BodyJust"],
        "Remote row-group reads via fsspec HTTP + pyarrow column pruning. Two-day slice "
        "(2022-12-01 → 2022-12-02): 50,399 rows, 16.74% prevalence. FE v2: 71.8% unseen vectors, "
        "851 cross-dataset label conflicts retained."))

    story.append(p(s["H2Custom"], "5.3 Experiment F stream freeze"))
    story.append(Preformatted(
        "REMOVE row r iff url(r) in U_raw OR normalize_url(url(r)) in U_norm\n"
        "Removed: 158 normalized-only overlaps\n"
        "Final: 50,241 rows; post-clean internal overlap = 0\n"
        "SHA-256: 496adde2…e257e8640",
        s["Eq"]))

    story.append(p(s["H2Custom"], "5.4 Experiment F DDAP protocol and results"))
    add_fig(story, "v15_f_ddap_protocol.png", "Figure 4. External DDAP temporal protocol.", s)
    story.append(table([
        ["Metric", "Value"],
        ["DDAP evaluations", "97"],
        ["Leakage violations", "0"],
        ["Promotions", "59 (60.8%)"],
        ["Final model", "v1.59 (from v1.0)"],
        ["Promoted mean ΔRecent F1", "+0.01374"],
        ["Max hist degradation vs v1.0", "−0.0137"],
        ["Bootstrap CIs excluding zero", "14/59"],
        ["Persistence positive rate", "60.5%"],
        ["Verdict", "MODERATE EXTERNAL SUPPORT"],
    ], [3.0 * inch, 3.4 * inch]))
    add_fig(story, "v15_e_vs_f_comparison.png", "Figure 5. Experiment E vs F descriptive comparison.", s)
    add_fig(story, "v15_f_outcomes.png", "Figure 6. F outcomes and sequential historical drift.", s)
    add_fig(story, "v15_f_persistence.png", "Figure 7. Persistence: promoted vs replaced on future holdouts.", s)
    add_fig(story, "v15_f_tests.png", "Figure 8. Protocol tests — 7/7 passed.", s)

    story.append(PageBreak())

    # 6–8
    story.append(p(s["H1Custom"], "6. Research Decisions"))
    story.append(table([
        ["Decision", "Rationale"],
        ["E post-mortem before F", "Quantify promotion fragility before external claims"],
        ["Do not run full Exp E", "E-dev sufficient; weak bootstrap support"],
        ["Stricter F leakage policy", "Remove raw OR normalized internal overlap"],
        ["Start F from v1.0", "Test independent adaptation, not E-dev v1.9"],
        ["δ frozen from E", "Prevent DeepURLBench becoming tuning dataset"],
        ["Single F execution", "Pre-registered external validation integrity"],
    ], [2.3 * inch, 4.1 * inch]))

    story.append(p(s["H1Custom"], "7. Challenges Encountered"))
    story.append(bullets(s["BulletBody"], [
        "Remote parquet access required fsspec wrapper — PyArrow cannot read HF URLs directly.",
        "High external promotion rate (60.8%) vs E-dev (15.8%) — DDAP less selective on DeepURLBench.",
        "Sequential δ accumulation: −0.0137 F1 from v1.0 despite valid per-step promotions.",
        "Only 14/59 bootstrap CIs exclude zero — inferential support partial.",
        "Replaced-model snapshots not persisted; persistence recomputed from archive chain.",
    ]))

    story.append(p(s["H1Custom"], "8. Solutions Implemented"))
    story.append(bullets(s["BulletBody"], [
        "prepare_deepurlbench_external.py with column-pruned remote reads.",
        "experiment_f_freeze.py with deterministic overlap removal and SHA-256.",
        "Isolated Experiment F model directory bootstrapping v1.0.",
        "Full F orchestration mirroring E DDAP semantics with external tier.",
        "recompute_experiment_f_persistence.py — 2,751 counterfactual comparisons.",
        "Notebook 12 artefact-only viva notebook with embedded outputs.",
    ]))

    # 9–12
    story.append(p(s["H1Custom"], "9. Screenshots / Diagrams"))
    story.append(p(s["BodyJust"],
        "Milestone figures: docs/report-figures/v15/. Experiment F run figures: reports/experiment_f/figures/. "
        "See docs/Project_Report_v15.md for full equation-level narrative."))

    story.append(p(s["H1Custom"], "10. Next Development Tasks"))
    story.append(bullets(s["BulletBody"], [
        "Dissertation final chapter integrating Experiments A–F.",
        "Use F safe_to_claim / not_safe_to_claim in discussion.",
        "Discuss sequential δ accumulation as limitation.",
        "Archive F reproducibility manifest (SHA, config, preregistration).",
        "Do not retune DDAP on F outcomes — external validation closed.",
    ]))

    story.append(p(s["H1Custom"], "11. Version History"))
    story.append(table([
        ["Version", "Milestone"],
        ["v13", "Exp A, MAGG, PPAW design"],
        ["v14", "PPAW, Exp D, Exp E DDAP, 9 promotions"],
        ["v15", "E post-mortem, DeepURLBench, Exp F external validation, 59 promotions"],
    ], [1.2 * inch, 5.2 * inch]))

    story.append(p(s["H1Custom"], "12. Images"))
    story.append(p(s["BodyJust"],
        "PNG assets in docs/report-figures/v15/ for independent dissertation insertion. "
        "Previous reports (v14 and earlier) preserved."))

    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4,
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.65 * inch, bottomMargin=0.65 * inch,
        title=f"Project Report {VERSION}", author="Banujan Ravishankar")
    doc.build(story)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    verify_markdown()
    build_pdf()
    print("Wrote", OUT_PDF)


if __name__ == "__main__":
    main()
