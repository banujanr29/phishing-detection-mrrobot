"""Generate docs/Project_Report_v14.pdf (Markdown is authored at docs/Project_Report_v14.md)."""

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
FIG = DOCS / "report-figures" / "v14"
OUT_PDF = DOCS / "Project_Report_v14.pdf"
OUT_MD = DOCS / "Project_Report_v14.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v14"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "PPAW Implementation (Experiment C validation), Root-Cause Investigations, "
    "Recent-Window Retraining (Experiment D), and Dual-Distribution Adaptive Promotion (Experiment E)"
)
MASTER_SHA = "8455bf5fc4fc37f2194686722f921282250180500ccecd8b6260f775fd05ae8e"


def styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=base["Title"],
            fontSize=14,
            leading=18,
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
            spaceAfter=4,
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
            spaceBefore=9,
            spaceAfter=4,
            textColor=colors.HexColor("#2F4F4F"),
        )
    )
    base.add(
        ParagraphStyle(
            name="H3Custom",
            parent=base["Heading3"],
            fontSize=10,
            spaceBefore=7,
            spaceAfter=3,
            textColor=colors.HexColor("#334455"),
        )
    )
    base.add(
        ParagraphStyle(
            name="BodyJust",
            parent=base["Normal"],
            fontSize=9.5,
            leading=13,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            name="BulletBody",
            parent=base["Normal"],
            fontSize=9.5,
            leading=12.5,
            leftIndent=8,
            spaceAfter=2,
        )
    )
    base.add(
        ParagraphStyle(
            name="Eq",
            parent=base["Code"],
            fontSize=8.5,
            leading=11,
            backColor=colors.HexColor("#F5F7F7"),
            borderPadding=6,
            spaceBefore=4,
            spaceAfter=8,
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
            spaceBefore=2,
            spaceAfter=10,
        )
    )
    return base


def p(style, text):
    return Paragraph(text.replace("\n", "<br/>"), style)


def bullets(style, items):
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


def table(data, col_widths):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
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
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F4F8F8")],
                ),
            ]
        )
    )
    return t


def add_fig(story, name, caption, s, width=6.3 * inch):
    path = FIG / name
    if path.exists():
        story.append(Image(str(path), width=width, height=width * 0.55))
        story.append(p(s["Caption"], caption))


def verify_markdown() -> None:
    if not OUT_MD.exists():
        raise FileNotFoundError(
            f"Expected authored markdown at {OUT_MD}. "
            "Write docs/Project_Report_v14.md before generating the PDF."
        )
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
    story.append(
        p(
            s["CoverSub"],
            "Frozen stack: FE v2 · XGBoost · PSI∧KS∧Performance · DDAP promotion (Exp E)",
        )
    )
    story.append(p(s["CoverSub"], f"Master SHA-256: {MASTER_SHA[:24]}…"))
    story.append(PageBreak())

    # 1 Executive Summary
    story.append(p(s["H1Custom"], "1. Executive Summary"))
    story.append(
        p(
            s["BodyJust"],
            "This report documents all research and engineering completed after Project Report v13. "
            "v13 closed with PPAW specified but not coded. This milestone implements PPAW-Exact, "
            "stress-tests it on Hard traffic, investigates structural root causes of adaptation failure, "
            "runs Recent-Window Retraining (Experiment D), and introduces Dual-Distribution Adaptive "
            "Promotion (Experiment E) — achieving nine promotions (deployed v1.0 → v1.9).",
        )
    )
    story.append(
        table(
            [
                ["Experiment", "Promotions", "Primary outcome"],
                ["C sanity + Hard 10k", "0", "PPAW identities OK; candidates worse than Exp A"],
                ["D-dev RWR W=10k", "0", "Validation ΔF1 ≈ −0.0068; paired D−A ≈ 0"],
                ["E-dev DDAP", "9", "Leakage-free recent holdout + stability gate"],
            ],
            [2.2 * inch, 1.2 * inch, 3.2 * inch],
        )
    )
    add_fig(
        story,
        "v14_milestone_timeline.png",
        "Figure 1. Milestone timeline since Project Report v13.",
        s,
    )

    # 2 Objectives
    story.append(p(s["H1Custom"], "2. Objectives Completed"))
    story.append(
        bullets(
            s["BulletBody"],
            [
                "Implement PPAW-Exact with Brent solve, normalization, safeguards, and 10 unit tests.",
                "Run PPAW sanity (Easy) and Hard 10k validation with postmortem analysis.",
                "Complete root-cause analysis 2: tier accumulation + FE v2 vector collapse.",
                "Publish Research Completion Strategy selecting RWR over progressive PPAW.",
                "Implement RWR (11 tests) and execute Experiment D-dev (10k/tier).",
                "Complete post-D stability–plasticity analysis with overlap audit.",
                "Pre-register DDAP (H=500, δ=0.004945) and implement with 16 unit tests.",
                "Execute Experiment E-dev: 57 valid evaluations, 9 promotions, notebooks 10–11.",
            ],
        )
    )

    # 3–4 Files
    story.append(p(s["H1Custom"], "3. Files Added"))
    story.append(
        table(
            [
                ["Path", "Purpose"],
                ["src/ml/adaptive/ppaw.py", "PPAW-Exact weight solver"],
                ["src/ml/adaptive/rwr.py", "Recent-window corpus slice"],
                ["src/ml/adaptive/ddap.py", "Dual-distribution promotion"],
                ["src/ml/experiment_d.py", "Experiment D orchestration"],
                ["src/ml/experiment_e.py", "Experiment E orchestration"],
                ["tests/ml/adaptive/test_ppaw.py", "PPAW identity tests (10)"],
                ["tests/ml/adaptive/test_rwr.py", "RWR window tests (11)"],
                ["tests/ml/adaptive/test_ddap.py", "DDAP promotion tests (16)"],
                ["reports/experiment_c/**", "PPAW sanity + Hard validation"],
                ["reports/root_cause_analysis_2/**", "Tier + FE investigations"],
                ["reports/experiment_d/dev/**", "Experiment D artefacts"],
                ["reports/root_cause_analysis_3/**", "Post-D analysis"],
                ["reports/experiment_e/dev/**", "E-dev pre-registration + promotions"],
                ["docs/report-figures/v14/**", "Milestone figures"],
            ],
            [2.7 * inch, 3.7 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(p(s["H1Custom"], "4. Files Modified"))
    story.append(
        table(
            [
                ["Path", "Change"],
                ["src/ml/adaptive/config.py", "PPAW, RWR, DDAP constants"],
                ["src/ml/adaptive/retraining_engine.py", "PPAW weights + RWR slice"],
                ["src/ml/adaptive/adaptive_pipeline.py", "DDAP scheduling hooks"],
                ["src/ml/adaptive/model_comparator.py", "DDAP promotion path"],
                ["tests/ml/adaptive/test_*.py", "Integration with new audit fields"],
            ],
            [2.8 * inch, 3.6 * inch],
        )
    )

    story.append(PageBreak())

    # 5 Technical Implementation
    story.append(p(s["H1Custom"], "5. Technical Implementation"))

    story.append(p(s["H2Custom"], "5.1 PPAW-Exact implementation and validation"))
    story.append(Preformatted(
        "w_i = lambda_{g_i} * mu_{y_i}\n"
        "gauge: lambda_O = 1, mu_- = 1\n"
        "C1: W_+ / W = pi*     (prior preservation)\n"
        "C2: W_A / W = rho*    (anti-dilution)\n"
        "mu(lambda) = r* (n_O- + lambda n_A-) / (n_O+ + lambda n_A+)   (E1)\n"
        "normalize: w_tilde_i = w_i / mean(w)                           (E4)",
        s["Eq"],
    ))
    story.append(
        p(
            s["BodyJust"],
            "<b>Sanity check (Easy, n_A=500):</b> branch ppaw_exact; |pi_hat − pi*| = 0; "
            "mean(w)=1; max/min=366.7; candidate still rejected (ΔF1 ≈ −0.0076).",
        )
    )
    add_fig(
        story,
        "v14_ppaw_sanity_identities.png",
        "Figure 2. PPAW identity checks on Easy sanity retrain.",
        s,
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Hard 10k validation:</b> 18/18 retrains ppaw_exact; mean candidate F1 0.9039 vs "
            "Exp A 0.9173; paired mean ΔF1 (PPAW − A) ≈ −0.0135; 0 promotions. Online metrics "
            "identical (no promotion). Postmortem: mu ≈ 0.13–0.17 suppresses adaptive phishing "
            "relative to adaptive legitimate on Hard-majority bags.",
        )
    )
    add_fig(
        story,
        "v14_experiment_c_hard_comparison.png",
        "Figure 3. Hard 10k — PPAW worsens candidate F1 vs Experiment A.",
        s,
    )

    story.append(p(s["H2Custom"], "5.2 Root-cause analysis 2 — structural bottlenecks"))
    story.append(
        p(
            s["BodyJust"],
            "<b>Tier accumulation:</b> during Hard-phase retrains, Hard-origin rows are 0.63%–29.9% "
            "of the adaptive bag (mean 7%); Easy+Medium ≈ 93%. Hard share of combined corpus "
            "≤ 6.23% at last Hard retrain against 850,868 original rows.",
        )
    )
    add_fig(
        story,
        "v14_tier_accumulation.png",
        "Figure 4. Hard-origin minority during Hard-phase retrains (Experiment A).",
        s,
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>FE v2 collapse:</b> 850,868 training URLs → 15,685 unique vectors (98.16% redundant). "
            "Tranco bare-domain pattern alone: 552,323 rows → 176 vectors. Redundancy is design + "
            "dataset composition, not an extractor bug.",
        )
    )

    story.append(PageBreak())
    story.append(p(s["H2Custom"], "5.3 Experiment D — Recent-Window Retraining"))
    story.append(Preformatted(
        "D_RWR = Original_train  UNION  tail_W(Adaptive)\n"
        "W = 10,000  (pre-registered)\n"
        "Promotion unchanged: F1_c > F1_d on validation",
        s["Eq"],
    ))
    add_fig(
        story,
        "v14_rwr_corpus.png",
        "Figure 5. RWR corpus vs Experiment A full-history corpus.",
        s,
    )
    story.append(
        table(
            [
                ["Metric", "Value"],
                ["Retrains", "58"],
                ["Promotions", "0"],
                ["Mean validation ΔF1", "−0.006797"],
                ["Paired D−A candidate F1", "+1.8×10⁻⁵"],
                ["Hard regime mean ΔF1 (in-sample)", "+0.0140"],
            ],
            [3.0 * inch, 3.4 * inch],
        )
    )
    add_fig(
        story,
        "v14_stability_plasticity.png",
        "Figure 6. Stability vs plasticity — validation gate vs Hard regime diagnostic.",
        s,
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Post-D analysis:</b> regime windows have 100% train/evaluation overlap (in-sample). "
            "Validation degradation is FP-dominated (+102 FP, +5 TP). Promotion gate correctly "
            "rejects prior-shift candidates.",
        )
    )

    story.append(p(s["H2Custom"], "5.4 Experiment E — Dual-Distribution Adaptive Promotion"))
    story.append(Preformatted(
        "Train on rows <= t; holdout = rows [t+1, t+H], H = 500\n"
        "INVALID if train intersect holdout != empty\n"
        "recent_pass:  F1_recent_c > F1_recent_d\n"
        "stability_pass: F1_hist_c >= F1_hist_d - delta\n"
        "PROMOTE <=> VALID AND recent_pass AND stability_pass\n"
        "delta = 0.004945  (bootstrap on deployed validation F1)",
        s["Eq"],
    ))
    add_fig(
        story,
        "v14_ddap_protocol.png",
        "Figure 7. DDAP temporal protocol with leakage invariant.",
        s,
    )
    story.append(
        table(
            [
                ["Metric", "Value"],
                ["DDAP evaluations", "57"],
                ["Valid / invalid (leakage)", "57 / 0"],
                ["Promotions", "9 (1 Medium, 8 Hard)"],
                ["Mean ΔRecent F1 (all)", "+0.000565"],
                ["Mean ΔHist F1 (all)", "+8.8×10⁻⁵"],
                ["Final deployed version", "v1.9"],
            ],
            [3.0 * inch, 3.4 * inch],
        )
    )
    add_fig(
        story,
        "v14_experiment_e_outcomes.png",
        "Figure 8. Experiment E-dev promotions and dual-metric deltas.",
        s,
    )

    # 6 Research decisions
    story.append(p(s["H1Custom"], "6. Research Decisions"))
    story.append(
        table(
            [
                ["Decision", "Rationale"],
                ["Implement PPAW before progressive Exp C", "De-risk solver; Hard stress exposes mu mechanism"],
                ["Defer official progressive PPAW", "Hard failure + strategy doc; RWR targets dilution"],
                ["RWR W = 10,000", "Single knob; matches dev subset scale"],
                ["DDAP dual gate", "D showed validation-only gate blocks plasticity"],
                ["H = 500", "Pre-registered; matches WINDOW_SIZE and cadence"],
                ["delta = 0.004945", "Deployed-only bootstrap; not adaptive rejection margin"],
                ["Omit FPR guard", "No independent epsilon evidence; report FP/FN only"],
            ],
            [2.3 * inch, 4.1 * inch],
        )
    )

    # 7–8
    story.append(p(s["H1Custom"], "7. Challenges Encountered"))
    story.append(
        bullets(
            s["BulletBody"],
            [
                "PPAW identities pass but Hard candidates worsen — mu ≪ 1 suppresses Hard phishing learning.",
                "Hard 10k cold-start is pessimistic vs progressive Exp A — easy to over-interpret.",
                "Tier accumulation structural — Hard cannot dominate adaptive bag under progressive protocol.",
                "FE v2 98% vector redundancy limits marginal adaptive information.",
                "RWR neutral on validation — removing dilution insufficient.",
                "D-dev Hard +0.014 is 100% in-sample — required post-D analysis before any claim.",
                "Easy-tier DDAP holdouts degenerate at threshold 0.5 (near-zero recent F1).",
            ],
        )
    )
    story.append(p(s["H1Custom"], "8. Solutions Implemented"))
    story.append(
        bullets(
            s["BulletBody"],
            [
                "PPAW module with exact solve, fallbacks, sanity CLI, and Hard validation runner.",
                "Written postmortem with evidence / mathematics / hypothesis tags.",
                "Root-cause analysis 2 with reproducible tier composition CSV.",
                "Research Completion Strategy documenting experiment decision tree.",
                "RWR module + Experiment D orchestrator + regime metrics + notebook 10.",
                "Post-D stability–plasticity analysis with overlap audit.",
                "DDAP pre-registration + module + Experiment E orchestrator + notebook 11.",
                "Nine promotions with version chain v1.0→v1.9 and DDAP audit metadata.",
            ],
        )
    )

    # 9–12
    story.append(p(s["H1Custom"], "9. Screenshots / Diagrams"))
    story.append(
        p(
            s["BodyJust"],
            "All milestone figures are stored as separate PNG files under docs/report-figures/v14/. "
            "See docs/Project_Report_v14.md for the full equation-level narrative.",
        )
    )
    story.append(p(s["H1Custom"], "10. Next Development Tasks"))
    story.append(
        bullets(
            s["BulletBody"],
            [
                "Dissertation synthesis chapter integrating Experiments A–E as a causal chain.",
                "Optional full-stream Experiment E for production-scale timing evidence.",
                "Report within-tier streaming metrics for E-dev under deployed v1.9.",
                "Do not run official progressive PPAW unless explicitly required.",
                "Defer FE v3 / FastAPI — adaptive question closable on current evidence.",
                "Archive final model v1.9 with reproducibility manifest.",
            ],
        )
    )
    story.append(p(s["H1Custom"], "11. Version History"))
    story.append(
        table(
            [
                ["Version", "Milestone"],
                ["v02–v12", "Dataset → FE → baselines → deploy bootstrap"],
                ["v13", "Exp A, rejection analysis, MAGG, PPAW design"],
                ["v14", "PPAW impl + Hard val, RCA-2, Exp D, RCA-3, Exp E, 9 promotions"],
            ],
            [1.2 * inch, 5.2 * inch],
        )
    )
    story.append(Spacer(1, 10))
    story.append(p(s["H1Custom"], "12. Images"))
    story.append(
        p(
            s["BodyJust"],
            "PNG assets live in docs/report-figures/v14/ for independent dissertation insertion. "
            "Previous reports (v13 and earlier) are preserved.",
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


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    verify_markdown()
    build_pdf()
    print("Wrote", OUT_PDF)


if __name__ == "__main__":
    main()
