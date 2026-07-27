"""Generate docs/Project_Report_v17.pdf (Markdown authored at docs/Project_Report_v17.md)."""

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
FIG = DOCS / "report-figures" / "v17"
OUT_PDF = DOCS / "Project_Report_v17.pdf"
OUT_MD = DOCS / "Project_Report_v17.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v17"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "Post-Experiment Mixed-Distribution Evaluation Design & Execution (Notebook 14)"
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
    story.append(p(s["CoverSub"], "Frozen stack: FE v2 · XGBoost · DDAP · Post-experiment three-world evaluation"))
    story.append(p(s["CoverSub"], f"Master SHA-256: {MASTER_SHA[:24]}…"))
    story.append(PageBreak())

    story.append(p(s["H1Custom"], "1. Executive Summary"))
    story.append(p(s["BodyJust"],
        "This report documents all research completed after Project Report v16. v16 closed the URL "
        "adaptive-learning arc with Experiment G (bounded replay memory, STRONGLY SUPPORTED). "
        "This milestone delivers a post-experiment snapshot evaluation — not Experiment H — scoring "
        "endpoint models v1.0, F v1.59 (deployed), and recovered G counterfactual across Historical, "
        "Recent (Jan 2023 DeepURLBench), and Mixed (50:50) frozen test worlds."))
    story.append(table([
        ["Model", "Historical F1", "Recent F1", "Mixed F1"],
        ["v1.0", "0.924", "0.408", "0.467"],
        ["F v1.59", "0.912", "0.570", "0.625"],
        ["G counterfactual", "0.905", "0.593", "0.645"],
    ], [1.5 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]))
    story.append(p(s["BodyJust"],
        "Primary bootstrap (Mixed, F − v1.0): ΔF1 = +0.158, 95% CI [+0.154, +0.162]. "
        "Adaptation significantly improves forward-temporal and mixed evaluation with a small "
        "historical stability cost. Absolute recent F1 remains moderate (~0.57–0.59)."))
    add_fig(story, "v17_milestone_timeline.png", "Figure 1. Milestone timeline since Project Report v16.", s)

    story.append(p(s["H1Custom"], "2. Objectives Completed"))
    story.append(bullets(s["BulletBody"], [
        "Final Mixed-Distribution Evaluation Design audit and preregistration.",
        "Phase 1: Freeze Historical, Recent (Jan 2023), and Mixed (50:50) test sets.",
        "Phase 2: Recover G counterfactual — G_RECOVERY_VERIFIED against Experiment G logs.",
        "Phase 3: Score v1.0, F v1.59, G at threshold 0.5; paired bootstrap B=2000.",
        "Notebook 14 executed as artefact-only post-experiment evaluation record.",
    ]))

    story.append(p(s["H1Custom"], "3. Files Added"))
    story.append(table([
        ["Path", "Purpose"],
        ["docs/Final_Mixed_Distribution_Evaluation_Design.md", "Pre-execution design + audit"],
        ["src/ml/final_model_evaluation.py", "Three-phase pipeline"],
        ["data/final_evaluation/*.parquet", "Frozen test components"],
        ["reports/final_model_evaluation/", "Metrics, bootstrap, G recovery"],
        ["notebooks/14_final_model_evaluation.ipynb", "Executed evaluation record"],
    ], [2.9 * inch, 3.5 * inch]))

    story.append(PageBreak())

    story.append(p(s["H1Custom"], "5. Technical Implementation"))
    story.append(p(s["H2Custom"], "5.1 Three evaluation worlds"))
    add_fig(story, "v17_three_worlds_diagram.png", "Figure 2. Historical, Recent, and Mixed evaluation worlds.", s)
    add_fig(story, "v17_dataset_construction.png", "Figure 3. Phase 1 dataset freeze pipeline.", s)
    story.append(Preformatted(
        "Mixed_Final = stratified Historical_50 (seed=42) + chronological Recent_50\n"
        "Mixed F1 from combined confusion matrix — not averaged component F1\n"
        "G recovery: O ∪ R_t ∪ M_t at train_end=49,499, eval ca68de99",
        s["Eq"]))

    story.append(p(s["H2Custom"], "5.2 Endpoint results and bootstrap"))
    add_fig(story, "v17_f1_three_worlds.png", "Figure 4. F1 across three frozen evaluation worlds.", s)
    add_fig(story, "v17_g_recovery_verification.png", "Figure 5. G recovery verification vs Experiment G logs.", s)
    add_fig(story, "v17_bootstrap_mixed.png", "Figure 6. Paired bootstrap ΔF1 comparisons.", s)
    story.append(table([
        ["Comparison", "World", "ΔF1", "95% CI"],
        ["F − v1.0", "Recent", "+0.162", "[+0.159, +0.166]"],
        ["F − v1.0", "Mixed", "+0.158", "[+0.154, +0.162]"],
        ["F − v1.0", "Historical", "−0.012", "[−0.014, −0.010]"],
        ["G − F", "Recent", "+0.023", "[+0.020, +0.025]"],
        ["G − F", "Mixed", "+0.020", "[+0.017, +0.022]"],
    ], [1.3 * inch, 1.1 * inch, 0.9 * inch, 2.3 * inch]))

    story.append(p(s["H2Custom"], "5.3 Stability–plasticity and error mechanism"))
    add_fig(story, "v17_stability_plasticity.png", "Figure 7. Stability–plasticity tradeoff scatter.", s)
    add_fig(story, "v17_error_mechanism.png", "Figure 8. ΔFP/ΔFN decomposition F vs v1.0.", s)
    add_fig(story, "v17_url_arc_closure.png", "Figure 9. URL research arc A–G + Notebook 14 closure.", s)

    story.append(PageBreak())

    story.append(p(s["H1Custom"], "6. Research Decisions"))
    story.append(table([
        ["Decision", "Rationale"],
        ["PARTIALLY valid (not final test)", "Historical test.csv used once for v1.0 in NB08"],
        ["January 2023 recent slice", "Chronologically after F/G Dec 2022 stream"],
        ["50:50 row-balanced mixture", "Controlled stress test, not production mix"],
        ["Combined CM for Mixed F1", "F1 is nonlinear; averaging prohibited"],
        ["G recovery before scoring", "Prevents new results influencing reconstruction"],
    ], [2.3 * inch, 4.1 * inch]))

    story.append(p(s["H1Custom"], "7. Challenges Encountered"))
    story.append(bullets(s["BulletBody"], [
        "G model not persisted during Experiment G — required deterministic recovery.",
        "Historical test prior use in NB08 — cannot claim never-inspected baseline.",
        "Bootstrap runtime on 100k rows — optimized to vectorized confusion counting.",
        "Prevalence shift: historical 6.1% vs recent 21.5% phishing.",
        "Absolute recent F1 moderate despite large relative gains.",
    ]))

    story.append(p(s["H1Custom"], "8. Solutions Implemented"))
    story.append(bullets(s["BulletBody"], [
        "recover_final_g_candidate() with verification against Experiment G holdout.",
        "Hard freeze checkpoint with SHA-256 before any model scoring.",
        "Fast paired bootstrap with inline F1 from TP/FP/TN/FN counts.",
        "Three-phase isolation — no scoring during dataset construction.",
        "Notebook 14 artefact-only reload; explicit limitation disclosure throughout.",
    ]))

    story.append(p(s["H1Custom"], "10. Next Development Tasks"))
    story.append(bullets(s["BulletBody"], [
        "Dissertation: Experiments A–G as adaptive arc; Notebook 14 as endpoint evaluation chapter.",
        "Conservative claims: improved forward-temporal generalization yes; production-ready no.",
        "Email modality track continues independently.",
        "No further URL adaptive experiments — arc closed at Experiment G + Notebook 14.",
    ]))

    story.append(p(s["H1Custom"], "11. Version History"))
    story.append(table([
        ["Version", "Milestone"],
        ["v15", "Exp F external validation, 59 promotions"],
        ["v16", "Exp G replay memory, STRONGLY SUPPORTED, URL arc complete"],
        ["v17", "Mixed-distribution design, Notebook 14, three-world endpoint comparison"],
    ], [1.2 * inch, 5.2 * inch]))

    story.append(p(s["H1Custom"], "12. Images"))
    story.append(p(s["BodyJust"],
        "PNG assets in docs/report-figures/v17/. Evaluation figures also in "
        "reports/final_model_evaluation/figures/. See docs/Project_Report_v17.md for full narrative."))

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
