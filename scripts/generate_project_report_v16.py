"""Generate docs/Project_Report_v16.pdf (Markdown authored at docs/Project_Report_v16.md)."""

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
FIG = DOCS / "report-figures" / "v16"
OUT_PDF = DOCS / "Project_Report_v16.pdf"
OUT_MD = DOCS / "Project_Report_v16.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v16"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = "Experiment G Design, G-dev Exploratory Run, and Full Confirmatory Replay-Memory Validation"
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
    story.append(p(s["CoverSub"], "Frozen stack: FE v2 · XGBoost · DDAP · Replay memory (Exp G)"))
    story.append(p(s["CoverSub"], f"Master SHA-256: {MASTER_SHA[:24]}…"))
    story.append(PageBreak())

    story.append(p(s["H1Custom"], "1. Executive Summary"))
    story.append(p(s["BodyJust"],
        "This report documents all research completed after Project Report v15. v15 closed with "
        "Experiment F external DDAP validation (59 promotions, MODERATE EXTERNAL SUPPORT). "
        "This milestone delivers Experiment G — bounded replay memory testing whether "
        "T_t^G = O ∪ R_t ∪ M_t improves recent generalization versus Experiment F's "
        "recent-window-only corpus T_t^F = O ∪ R_t."))
    story.append(table([
        ["Stage", "Rows", "Mean Δ_pair", "Verdict"],
        ["G-dev", "25,000", "+0.0172", "SUPPORT H_G → PROCEED"],
        ["Full G", "50,241", "+0.0205", "STRONGLY SUPPORTED"],
    ], [1.3 * inch, 1.0 * inch, 1.3 * inch, 2.8 * inch]))
    add_fig(story, "v16_milestone_timeline.png", "Figure 1. Milestone timeline since Project Report v15.", s)

    story.append(p(s["H1Custom"], "2. Objectives Completed"))
    story.append(bullets(s["BulletBody"], [
        "Experiment G design doc + Incremental XGBoost investigation (RUN G FIRST).",
        "SCR replay module + coupled F-vs-G orchestrator + 10 protocol tests.",
        "G-dev: 25k prefix, 49 evals, 0 leakage, CI excludes zero.",
        "Full G: 50,241 rows, 97 evals, REPLICATED, STRONGLY SUPPORTED.",
        "Notebook 13 executed with dev + full embedded outputs.",
    ]))

    story.append(p(s["H1Custom"], "3. Files Added"))
    story.append(table([
        ["Path", "Purpose"],
        ["src/ml/adaptive/replay_memory.py", "SCR algorithm + C1–C4 helpers"],
        ["src/ml/experiment_g*.py", "Orchestration, analysis, plots"],
        ["reports/experiment_g/dev|full/", "Separate artefact trees"],
        ["notebooks/13_experiment_g_*.ipynb", "Complete G research record"],
        ["docs/Experiment_G_Replay_Memory_Design.md", "Pre-registered protocol"],
    ], [2.7 * inch, 3.7 * inch]))

    story.append(PageBreak())

    story.append(p(s["H1Custom"], "5. Technical Implementation"))
    story.append(p(s["H2Custom"], "5.1 SCR replay memory"))
    add_fig(story, "v16_g_protocol_diagram.png", "Figure 2. Experiment G vs F training corpus (single-knob change).", s)
    story.append(Preformatted(
        "R_t = last W=10,000 eligible rows\n"
        "M_t = SCR sample from A_old, |M_t| <= 5,000, seed=42\n"
        "T_t^G = O ∪ R_t ∪ M_t  (G candidate, scratch XGBoost)\n"
        "T_t^F = O ∪ R_t        (F candidate, scratch XGBoost)",
        s["Eq"]))

    story.append(p(s["H2Custom"], "5.2 G-dev vs Full G confirmatory results"))
    add_fig(story, "v16_g_dev_vs_full_primary.png", "Figure 3. Primary endpoint: G-dev vs Full G.", s)
    add_fig(story, "v16_paired_delta_full.png", "Figure 4. Full G paired ΔRecent F1 over stream.", s)
    story.append(table([
        ["Metric", "Full G value"],
        ["Saturated evaluations", "78"],
        ["Mean paired ΔRecent F1", "+0.0205"],
        ["95% bootstrap CI", "[+0.0155, +0.0254]"],
        ["G wins / ties / losses", "69 / 1 / 8"],
        ["C2 weighted ΔF1", "+0.041 (874 rows)"],
        ["Late old-vector coverage", "18.7%"],
        ["Replay hypothesis", "STRONGLY SUPPORTED"],
        ["Architecture verdict", "INCONCLUSIVE"],
    ], [3.0 * inch, 3.4 * inch]))

    story.append(p(s["H2Custom"], "5.3 C1–C4 mechanism and coverage"))
    add_fig(story, "v16_c1_c4_mechanism.png", "Figure 5. C1–C4 weighted F1 and support counts.", s)
    add_fig(story, "v16_replay_coverage_phases.png", "Figure 6. Replay coverage degrades as |A_old| grows.", s)
    add_fig(story, "v16_c2_consistency.png", "Figure 7. C2 replay-only consistency across evaluations.", s)
    add_fig(story, "v16_url_pipeline_arc.png", "Figure 8. URL adaptive learning arc Experiments A–G.", s)
    add_fig(story, "v16_g_verdict_summary.png", "Figure 9. Confirmatory verdict summary.", s)

    story.append(PageBreak())

    story.append(p(s["H1Custom"], "6. Research Decisions"))
    story.append(table([
        ["Decision", "Rationale"],
        ["M = 5,000 fixed", "Pre-registered single-knob test"],
        ["Tier-1 coupled counterfactual", "Perfect paired comparison"],
        ["Scratch XGBoost only", "Snapshot deferred per investigation"],
        ["G-dev before full", "Pre-registered continuation rule"],
        ["No global-anchor gate", "Isolates replay factor"],
    ], [2.3 * inch, 4.1 * inch]))

    story.append(p(s["H1Custom"], "7. Challenges Encountered"))
    story.append(bullets(s["BulletBody"], [
        "Missing baseline_distribution.csv caused first two Full G runs to fail.",
        "Fixed 5k memory covers only ~19% of old FE diversity at stream end.",
        "G-candidate historical F1 slightly below F-candidate at stream end.",
        "Volatility not improved — only non-inferior within guard band.",
        "C4 never-seen stratum dominates holdout volume (~24,587 rows).",
    ]))

    story.append(p(s["H1Custom"], "8. Solutions Implemented"))
    story.append(bullets(s["BulletBody"], [
        "_ensure_baseline_distribution() from train.csv FE columns.",
        "Separate dev/ and full/ artefact directories.",
        "Dev-vs-full replication table with classification.",
        "C2 consistency and coverage phase instrumentation.",
        "Notebook 13 artefact-only research record.",
    ]))

    story.append(p(s["H1Custom"], "10. Next Development Tasks"))
    story.append(bullets(s["BulletBody"], [
        "Dissertation final chapter — Experiments A–G complete URL arc.",
        "Conservative claims: recent gain yes; forgetting solved — no.",
        "Future work: global-anchor gate, snapshot XGBoost, production eval.",
        "Email modality track continues separately from URL Experiment G.",
    ]))

    story.append(p(s["H1Custom"], "11. Version History"))
    story.append(table([
        ["Version", "Milestone"],
        ["v14", "Exp E DDAP, 9 promotions"],
        ["v15", "Exp F external validation, 59 promotions"],
        ["v16", "Exp G replay memory, STRONGLY SUPPORTED, URL arc complete"],
    ], [1.2 * inch, 5.2 * inch]))

    story.append(p(s["H1Custom"], "12. Images"))
    story.append(p(s["BodyJust"],
        "PNG assets in docs/report-figures/v16/. Full G run figures in "
        "reports/experiment_g/full/figures/. See docs/Project_Report_v16.md for full narrative."))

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
