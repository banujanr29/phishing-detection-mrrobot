"""Generate docs/Project_Report_v13.pdf (Markdown is authored at docs/Project_Report_v13.md)."""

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
FIG = DOCS / "report-figures" / "v13"
OUT_PDF = DOCS / "Project_Report_v13.pdf"
OUT_MD = DOCS / "Project_Report_v13.md"
REPORT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
VERSION = "v13"
TITLE = "Adaptive Phishing Detection Framework"
MILESTONE = (
    "Notebook 09 Experiment A, Rejection Analysis, MAGG (Experiment B), "
    "and Experiment C PPAW Mathematical Design"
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
    """Markdown is the authored long-form report; do not overwrite it here."""
    if not OUT_MD.exists():
        raise FileNotFoundError(
            f"Expected authored markdown at {OUT_MD}. "
            "Write docs/Project_Report_v13.md before generating the PDF."
        )
    print("Preserved authored markdown:", OUT_MD, f"({OUT_MD.stat().st_size} bytes)")


def build_pdf():
    s = styles()
    story = []

    # Cover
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
            "Frozen stack: FE v2 · XGBoost · PSI∧KS∧Performance · F1 promotion",
        )
    )
    story.append(
        p(
            s["CoverSub"],
            f"Master SHA-256: {MASTER_SHA[:24]}…",
        )
    )
    story.append(PageBreak())

    # 1 Executive Summary
    story.append(p(s["H1Custom"], "1. Executive Summary"))
    story.append(
        p(
            s["BodyJust"],
            "This report documents all research and engineering completed after Project Report v12. "
            "The adaptive URL pipeline moved from a bootstrapped deployment into measured streaming "
            "experiments. The scientific arc of this milestone is: (1) measure the frozen adaptive "
            "protocol under difficulty-ordered traffic (Experiment A); (2) explain why candidates never "
            "promoted (rejection analysis); (3) control cost without changing drift physics or promotion "
            "ethics (MAGG / Experiment B); (4) specify the next adaptation-quality intervention as "
            "mathematics (PPAW / Experiment C design).",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "Experiment A on full Easy→Medium→Hard streams (~78.6k URLs/tier) produced a stark negative "
            "result: 336 retraining events, 336 rejected candidates, zero promotions, and mean candidate "
            "ΔF1 ≈ −0.00691 relative to the deployed model. That negative result is scientifically "
            "valuable. It shows that the current unweighted retrain corpus rule cannot clear the frozen "
            "promotion gate under the intended stream difficulty model.",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "Follow-on work therefore did not relax FE v2, XGBoost hyperparameters, conjunctive drift, or "
            "the strict F1 promotion inequality. Instead it (a) reduced redundant compute with the "
            "Minimum Adaptive Growth Gate (MAGG, G = 2000), validated on a 10k/tier development subset "
            "(60 cycles, 15 retrains, 43 suppressions ≈74% of drift cycles, 0 promotions), and "
            "(b) designed Prior-Preserving Adaptive Weighting (PPAW): keep membership unchanged; set "
            "sample weights so the effective training phishing rate equals the validation prior "
            "(π* ≈ 0.06125) while adaptive rows receive a fixed weight share (ρ* = 0.15). PPAW is "
            "specified mathematically in this milestone but not yet coded.",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>What remained frozen:</b> FE contract fe_v2_canonical / matrix v2; XGBoost champion "
            "recipe; drift = PSI ∧ KS ∧ Performance; promotion = candidate_f1 &gt; current_f1; master "
            "identity and Catalog v2; for Experiments A/B, unweighted corpus membership "
            "original ∪ all adaptive.",
        )
    )
    add_fig(
        story,
        "v13_milestone_timeline.png",
        "Figure 1. Milestone timeline since Project Report v12.",
        s,
    )

    # 2 Objectives
    story.append(p(s["H1Custom"], "2. Objectives Completed"))
    story.append(
        bullets(
            s["BulletBody"],
            [
                "Freeze Easy/Medium/Hard streams from novelty+uncertainty difficulty scores (no within-tier shuffle).",
                "Publish NB09 evaluation methodology (within-tier Adaptive−Static primary contrasts; no Easy-vs-Hard Accuracy ranking).",
                "Implement NB09 runner with progressive state, protocol freeze JSON, caching, resume, and artefact isolation.",
                "Execute Experiment A on full progressive streams under MAGG disabled.",
                "Analyse all 336 candidate rejections with event-level and aggregate diagnostics.",
                "Design and implement MAGG as an opt-in Experiment B factor (default off).",
                "Validate Experiment B on a 10k/tier development subset without overwriting Experiment A.",
                "Complete Experiment C root-cause analysis and PPAW mathematical specification (design only).",
            ],
        )
    )

    # 3–4 Files
    story.append(p(s["H1Custom"], "3. Files Added"))
    story.append(
        table(
            [
                ["Path", "Purpose"],
                ["notebooks/urls/09_*.ipynb", "NB09 adaptive evaluation notebook"],
                ["src/ml/nb09_experiment.py", "Exp A/B orchestration"],
                ["src/ml/nb09_rejection_analysis.py", "Rejection diagnostics"],
                ["scripts/run_nb09_experiment.py", "CLI (--enable-magg, resume, report-dir)"],
                ["docs/NB09_Evaluation_Plan.md", "Eval methodology"],
                ["docs/Pre_Retraining_Gate_Recommendation.md", "MAGG design authority"],
                ["docs/Experiment_C_Root_Cause_Recommendation.md", "Why candidates failed"],
                ["docs/Experiment_C_PPAW_Mathematical_Design.md", "PPAW equations & spec"],
                ["reports/stream_difficulty/**", "Difficulty scores + E/M/H streams"],
                ["reports/nb09/**", "Experiment A artefacts"],
                ["reports/nb09/rejection_analysis/**", "Rejection tables/figures"],
                ["reports/experiment_b/dev/**", "Experiment B development run"],
                ["docs/report-figures/v13/**", "Milestone figures"],
                ["docs/Project_Report_v13.md/.pdf", "This report"],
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
                ["src/ml/adaptive/config.py", "ENABLE_MAGG=False, MIN_ADAPTIVE_GROWTH_FOR_RETRAIN=2000"],
                ["src/ml/adaptive/adaptive_pipeline.py", "MAGG gate after drift / before train; audit logging"],
                ["src/ml/adaptive/__init__.py", "Export MAGG symbols"],
                ["scripts/run_nb09_experiment.py", "CLI --enable-magg / growth / report-dir"],
                ["tests/ml/adaptive/test_adaptive_pipeline.py", "MAGG on/off + suppress/growth tests"],
            ],
            [2.8 * inch, 3.6 * inch],
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Not modified</b> by MAGG or by the PPAW design: FE package logic, drift_detector "
            "thresholds, model_comparator promotion inequality, champion hyperparameters.",
        )
    )

    story.append(PageBreak())

    # 5 Technical Implementation
    story.append(p(s["H1Custom"], "5. Technical Implementation"))

    story.append(p(s["H2Custom"], "5.1 Difficulty streams and evaluation principles"))
    story.append(
        p(
            s["BodyJust"],
            "<b>Why difficulty tiers exist.</b> Adaptive learning must be evaluated under controlled "
            "difficulty escalation, not under an i.i.d. reshuffle that destroys stream semantics. Each "
            "eligible URL received a difficulty score combining Isolation-Forest novelty relative to the "
            "FE v2 training distribution and predictive uncertainty from the deployed XGBoost model. "
            "Tertile cuts formed Easy, Medium, and Hard stream CSVs. Within each tier, rows keep ascending "
            "sample_index order (no shuffle). The experiment streams Easy then Medium then Hard so adaptive "
            "state accumulates across tiers.",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Prevalence consequence (intentional confound).</b> Easy ≈ 19.8% phishing, Medium ≈ 23.5%, "
            "Hard ≈ 85.2%, while original train/validation ≈ 6.13%. Therefore dissertation reporting uses "
            "within-tier Adaptive − Static deltas rather than ranking tiers by Accuracy.",
        )
    )
    add_fig(
        story,
        "v13_prior_mismatch.png",
        "Figure 2. Phishing prevalence mismatch across corpora (motivates π* alignment).",
        s,
    )

    story.append(p(s["H2Custom"], "5.2 Experiment A — full adaptive protocol"))
    story.append(
        p(
            s["BodyJust"],
            "Experiment A disables MAGG. For each verified sample the runner predicts with deployed "
            "XGBoost, records probability/confidence/label, and appends to the adaptive dataset and sliding "
            "window of size WINDOW_SIZE = 500. Every 500 verified samples (window full), it calls "
            "evaluate_adaptive_cycle.",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Why this protocol was run first.</b> Project Report v12 audited the adaptive stack but did "
            "not measure it under streaming traffic. Experiment A is the mandatory empirical baseline: "
            "without it, any gate or weighting change would be unanchored.",
        )
    )
    story.append(Preformatted(
        "drift = PSI  AND  KS  AND  Performance\n"
        "D     = Original_train  UNION  Adaptive_all\n"
        "w_i   = 1  for all i                         (Experiments A/B)\n"
        "Promote  <=>  F1_c > F1_d\n"
        "DeltaF1  :=  F1_c - F1_d",
        s["Eq"],
    ))
    add_fig(
        story,
        "v13_experiment_a_protocol.png",
        "Figure 3. Experiment A adaptive cycle (MAGG off).",
        s,
    )
    story.append(
        table(
            [
                ["Quantity", "Value"],
                ["Cycles evaluated", "471"],
                ["Drift + retrain events", "336"],
                ["Promotions / rejections", "0 / 336"],
                ["Mean DeltaF1 (cand - deploy)", "-0.00691"],
                ["DeltaF1 range", "-0.0113 ... -0.0060"],
                ["Mean dP / dR / dROC-AUC", "-0.00767 / -0.00625 / -0.00936"],
                ["Typical candidate validation F1", "~0.917"],
                ["Deployed comparison F1", "0.9239"],
                ["Final model version", "v1.0"],
                ["Mean retrain / non-retrain cycle", "~13.1 s / ~1.8 s"],
                ["Share of cycle time in retrains", "~94.7%"],
            ],
            [3.0 * inch, 3.4 * inch],
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Interpretation.</b> Drift fires often (as expected under Easy→Hard escalation). Retraining "
            "fires every time drift fires (MAGG off). The promotion gate never opens. Candidates are "
            "systematically slightly worse than the deployed model on validation F1, not randomly noisy "
            "around the threshold.",
        )
    )

    story.append(p(s["H2Custom"], "5.3 Rejection analysis — equations of the promotion gate"))
    story.append(
        p(
            s["BodyJust"],
            "All 336 retrain events left comparison artefacts. Formal reason was always: Current model "
            "retained because candidate_f1 ≤ current_f1. Across all events, DeltaF1 &lt; 0 with no "
            "|DeltaF1| ≤ 10^-4 near-ties — the gate is not “almost firing.”",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "Secondary metrics move with F1: precision almost always down; recall usually down "
            "(both-down mode dominant); ROC-AUC always down. Hard tier shows the largest precision deficit "
            "(mean ΔP ≈ −0.015). Critically:",
        )
    )
    story.append(Preformatted(
        "corr( DeltaF1 , adaptive_phishing_prevalence )  ≈  -0.65",
        s["Eq"],
    ))
    story.append(
        p(
            s["BodyJust"],
            "<b>Why rejection analysis was required before changing the protocol.</b> Without it, a natural "
            "but incorrect response would be “retrain more often” or “upweight adaptive phishing.” The "
            "correlation evidence shows that amplifying adaptive prevalence would likely worsen the "
            "promotion deficit.",
        )
    )
    add_fig(
        story,
        "v13_rejection_analysis.png",
        "Figure 4. Rejection margins and per-tier mean deltas.",
        s,
    )

    story.append(PageBreak())
    story.append(p(s["H2Custom"], "5.4 MAGG — Minimum Adaptive Growth Gate (why and how)"))
    story.append(
        p(
            s["BodyJust"],
            "Between consecutive Experiment A retrains, adaptive growth was 500 samples in 329/335 intervals "
            "and absolute change in candidate validation F1 had median ≈ 0.00019 (87% of consecutive pairs "
            "&lt; 0.0005; 99% &lt; 0.001). Successive candidates were nearly identical on the promotion "
            "metric, yet each cost a full XGBoost fit on ~1.0M–1.2M rows. The compute purchased almost no "
            "decision diversity.",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Legal insertion point.</b> MAGG sits after drift_detected == True and before "
            "train_candidate_model. Drift statistics and artefacts remain; only actuation (retrain) may "
            "be suppressed. This is a cost-control / sample-accumulation factor, not a change to drift "
            "physics or promotion ethics.",
        )
    )
    story.append(Preformatted(
        "After drift_detected = True:\n"
        "  if not ENABLE_MAGG:                         allow retrain   # Experiment A\n"
        "  else if last_retrain_size is None:           allow           # first attempt\n"
        "  else if n_adaptive - last_retrain_size >= G: allow\n"
        "  else:                                       suppress; log drift only\n"
        "\n"
        "G = MIN_ADAPTIVE_GROWTH_FOR_RETRAIN = 2000\n"
        "ENABLE_MAGG default = False   # preserve Experiment A reproducibility",
        s["Eq"],
    ))
    story.append(
        p(
            s["BodyJust"],
            "<b>Why G = 2000.</b> Counterfactual replay of Experiment A estimated ~74% fewer retrains and "
            "~60% lower cycle runtime without changing the deployed path (still zero promotions — there "
            "were none to miss). Alternatives (novelty thresholds, information-gain triggers, stability "
            "proxies) either need new sensors, are path-dependent, or cannot be counterfactually audited "
            "from existing NB09 artefacts. Growth-since-last-retrain is measurable and auditable.",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "When MAGG is off, no MAGG fields are written (Experiment A schema unchanged). When on, cycles "
            "record gate_checked, adaptive_dataset_size, last_retrain_adaptive_size, "
            "growth_since_last_retrain, gate_threshold, retrain_allowed, "
            "retrain_suppressed_by_growth_gate, suppression_reason; on retrain also "
            "retraining_duration, candidate_training_size, candidate_validation_metrics.",
        )
    )
    add_fig(
        story,
        "v13_magg_gate.png",
        "Figure 5. MAGG placement after drift and before training.",
        s,
    )

    story.append(p(s["H2Custom"], "5.5 Experiment B development validation"))
    story.append(
        p(
            s["BodyJust"],
            "Experiment B was validated on a development subset (first 10,000 samples per tier) with MAGG "
            "enabled and outputs isolated under reports/experiment_b/dev/. This run tests gate correctness "
            "and runtime behaviour, not final dissertation effect sizes on full streams.",
        )
    )
    story.append(
        table(
            [
                ["Metric", "Value"],
                ["Cycles", "60"],
                ["Drift detected", "58"],
                ["Retrains triggered", "15"],
                ["MAGG suppressions", "43 (~74% of drift)"],
                ["Promotions", "0"],
                ["Mean retrain / non-retrain cycle", "~11.3 s / ~1.4 s"],
                ["Final adaptive dataset size", "30,000"],
                ["Final model version", "v1.0"],
            ],
            [3.0 * inch, 3.4 * inch],
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "Suppression reasons observed were exclusively growth_since_last_retrain ∈ {500, 1000, 1500} "
            "&lt; gate_threshold 2000, confirming the gate fires at the intended intermediate cadences "
            "between allowed retrains.",
        )
    )
    add_fig(
        story,
        "v13_experiment_b_dev_stats.png",
        "Figure 6. Experiment B development cycle outcomes.",
        s,
    )

    story.append(PageBreak())
    story.append(p(s["H2Custom"], "5.6 Experiment C — root cause and PPAW design"))
    story.append(
        p(
            s["BodyJust"],
            "MAGG reduces unnecessary compute but does not create promotions. Experiment C therefore asks "
            "why candidates underperform. The root engineering cause is the unweighted corpus construction "
            "used at every retrain, which produces three interacting mechanisms:",
        )
    )
    story.append(
        bullets(
            s["BulletBody"],
            [
                "<b>Class-prior mismatch.</b> Validation π ≈ 0.061 vs adaptive cumulative ≈ 0.43 (Hard ≈ 0.85). Unweighted ERM trains under a shifted prior while promotion evaluates F1 on rare-phishing validation.",
                "<b>Dilution.</b> Even at full stream end, adaptive rows remain ≤≈22% of D against ~851k originals, so adaptive patterns contribute little to empirical risk.",
                "<b>Conflicting regimes.</b> Progressive Easy→Hard accumulation mixes dissimilar regimes into one bag without regime-aware weighting.",
            ],
        )
    )
    add_fig(
        story,
        "v13_root_cause_chain.png",
        "Figure 7. Causal chain from corpus construction to rejection.",
        s,
    )

    story.append(p(s["H3Custom"], "5.6.1 Why not adaptive-only upweighting?"))
    story.append(
        p(
            s["BodyJust"],
            "Because corr(DeltaF1, adaptive prevalence) ≈ −0.65, adaptive-only upweighting would amplify "
            "the dominant failure mode (prior shift) while only partially addressing dilution. That is why "
            "Experiment C specifies a dual-moment solution.",
        )
    )

    story.append(p(s["H3Custom"], "5.6.2 PPAW weight equations (design only — not yet coded)"))
    story.append(
        p(
            s["BodyJust"],
            "PPAW keeps membership D = O ∪ A unchanged and introduces bilinear weights combining group and "
            "class factors. Pre-registered targets: π* = exact validation phishing rate ≈ 0.0612548 "
            "(promotion-aligned; not test); ρ* = 0.15 (meaningful adaptive mass without adaptive dominance).",
        )
    )
    story.append(Preformatted(
        "w_i = lambda_{g_i} * mu_{y_i}\n"
        "gauge:  lambda_O = 1,   mu_- = 1\n"
        "r* = pi* / (1 - pi*)\n"
        "\n"
        "Constraint C1 (prior):     W_+ / W = pi*\n"
        "Constraint C2 (anti-dilution): W_A / W = rho*\n"
        "\n"
        "mu(lambda) = r* * (n_O- + lambda * n_A-) / (n_O+ + lambda * n_A+)     (E1)\n"
        "choose lambda* > 0 so adaptive weight share equals rho*               (E2)\n"
        "mu* = mu(lambda*)\n"
        "\n"
        "row weights:\n"
        "  O,y=1 -> mu* ;  O,y=0 -> 1 ;  A,y=1 -> lambda* mu* ;  A,y=0 -> lambda*\n"
        "normalize:  w_tilde_i = w_i / mean(w)                                 (E4)\n"
        "fit XGBoost(..., sample_weight=w_tilde) with champion hyperparameters\n"
        "promote iff F1_c > F1_d   (unchanged)",
        s["Eq"],
    ))
    story.append(
        p(
            s["BodyJust"],
            "<b>Intuition.</b> λ says “pay more attention to adaptive rows” (anti-dilution). μ says “do not "
            "let the phishing-heavy adaptive bag pull the training prior away from validation” (prior "
            "preservation). Because weights factor, adaptive phishing and adaptive legitimate are both "
            "boosted by λ, then phishing in both groups is adjusted by μ.",
        )
    )
    story.append(
        p(
            s["BodyJust"],
            "<b>Rejected alternatives:</b> adaptive-only upweighting (worsens prior); original downsampling "
            "(discards coverage); sklearn-style class_weight only (usually π≈0.5, ignores dilution); random "
            "oversampling (multiplicity artefacts); SMOTE (synthesizes features → violates FE v2).",
        )
    )
    add_fig(
        story,
        "v13_ppaw_design.png",
        "Figure 8. PPAW dual constraints and factored weights.",
        s,
    )

    # 6 Research decisions
    story.append(p(s["H1Custom"], "6. Research Decisions"))
    story.append(
        table(
            [
                ["Decision", "Rationale (why)"],
                ["Within-tier primary metrics", "Hard prevalence confound invalidates cross-tier Accuracy"],
                ["Easy→Medium→Hard, no shuffle", "Controlled escalation + stream semantics"],
                ["Cadence = 500", "Align with WINDOW_SIZE; one frozen schedule"],
                ["Keep strict F1 promotion", "Ethics frozen; diagnose failures instead of relaxing gate"],
                ["Unweighted corpus for A/B", "Frozen baseline; later shown to be the bottleneck"],
                ["MAGG opt-in, default off", "Preserve Exp A reproducibility and log schema"],
                ["G = 2000 (4× window)", "Balance compute cut vs adaptation latency; auditably counterfactual"],
                ["Exp B first on 10k/tier", "Gate correctness without claiming full-stream effect sizes"],
                ["PPAW over adaptive-only boost", "Exp A DeltaF1 worsens as adaptive prevalence rises"],
                ["pi* from validation, not test", "Promotion-aligned prior; avoid leakage"],
                ["rho* = 0.15", "Meaningful adaptive mass without adaptive dominance"],
                ["PPAW keeps all rows", "Minimal intervention; preserves original champion support"],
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
                "PermissionError writing Hard online_predictions during Experiment A → atomic writes, full CSV alias, warm-start resume.",
                "Zero promotions despite 336 candidates → rejection science + corpus prior analysis (not more retrains).",
                "Frequent drift with redundant XGBoost refits (~13 s) dominating runtime → MAGG.",
                "Need Exp B without destroying Exp A artefacts → separate report root + MAGG flag (default off).",
                "Temptation to “just upweight adaptive” would amplify the measured prior-shift failure mode → PPAW dual constraints.",
                "Temptation to relax frozen promotion/drift/FE after zero promotions → resisted to keep causal attribution clean.",
            ],
        )
    )
    story.append(p(s["H1Custom"], "8. Solutions Implemented"))
    story.append(
        bullets(
            s["BulletBody"],
            [
                "NB09 runner with caching, cadence control, resume, protocol freeze JSON, and artefact isolation.",
                "Atomic CSV writes + online_predictions_full.csv fallback; Hard resume via warm-start from prior tiers.",
                "Rejection analysis pipeline with per-event deltas, failure modes, and figures.",
                "MAGG in AdaptiveLearningPipeline with A-identical default and B audit fields; unit tests.",
                "Experiment B development validation with runtime/gate/retrain summaries.",
                "Authoritative design docs for MAGG and PPAW (implementation of PPAW deferred to next milestone).",
            ],
        )
    )

    # 9
    story.append(p(s["H1Custom"], "9. Screenshots / Diagrams"))
    story.append(
        p(
            s["BodyJust"],
            "All milestone figures are stored as separate PNG files under docs/report-figures/v13/ "
            "(timeline, Exp A protocol, rejection analysis, prior mismatch, MAGG, Exp B stats, "
            "root-cause chain, PPAW design). Each figure uses large fonts and spacing for dissertation "
            "readability. See also the authored markdown docs/Project_Report_v13.md for the full "
            "equation-level narrative mirrored in this PDF.",
        )
    )

    # 10
    story.append(p(s["H1Custom"], "10. Next Development Tasks"))
    story.append(
        bullets(
            s["BulletBody"],
            [
                "Implement PPAW-Exact behind an Experiment C flag (default off); unit-test π* and ρ* identities after weighting.",
                "Run Experiment C on the same 10k/tier development subset, then full streams if promising.",
                "Compare promotions, DeltaF1, and λ*/μ* trajectories against Experiments A and B.",
                "Optionally reconcile deployed metadata F1 to validation (minor ≈0.0008 vs the −0.007 mean gap).",
                "Optionally run full-stream Experiment B if dissertation needs production-scale MAGG timing.",
                "Defer FastAPI/UI until a promotable adaptive path is empirically demonstrated.",
            ],
        )
    )

    # 11–12
    story.append(p(s["H1Custom"], "11. Version History"))
    story.append(
        table(
            [
                ["Version", "Milestone"],
                ["v02–v08", "Dataset → FE → baselines → tuning"],
                ["v09", "NB08 test evaluation + SHAP"],
                ["v10", "Adaptive backend foundation"],
                ["v11", "PhiUSIIL RCA + FE v2 decision"],
                ["v12", "FE v2 implementation, deploy bootstrap, pre-NB09 audit"],
                ["v13", "NB09 Exp A, rejection analysis, MAGG Exp B (dev), PPAW design"],
            ],
            [1.2 * inch, 5.2 * inch],
        )
    )
    story.append(Spacer(1, 10))
    story.append(p(s["H1Custom"], "12. Images"))
    story.append(
        p(
            s["BodyJust"],
            "PNG assets for this report live in docs/report-figures/v13/ and are intentionally separate "
            "from the PDF so they can be inserted into the dissertation independently. Previous reports "
            "(v12 and earlier) are preserved and not overwritten.",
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
